#include "csrc/server/tool_calls.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "csrc/server/dsv4_chat.h"
#include "csrc/server/harmony_stream.h"

namespace tnd {
namespace server {

using ojson = nlohmann::ordered_json;
using json = nlohmann::json;

const char kHermesToolCallOpen[] = "<tool_call>";
const char kHermesToolCallClose[] = "</tool_call>";

namespace {

const std::string kOpen = kHermesToolCallOpen;
const std::string kClose = kHermesToolCallClose;
// Harmony: a function call's recipient is `functions.NAME` (vLLM
// harmony_utils.py is_function_recipient / extract_function_from_recipient).
const std::string kHarmonyFunctions = "functions.";
constexpr size_t npos = std::string::npos;

// JSON text with Python's default separators (", " and ": ") and UTF-8 left
// as it is: what vLLM's Hermes parser returns as `arguments`
// (json.dumps(arguments, ensure_ascii=False)). Key order is the model's.
void py_dump(const ojson& j, std::string& out) {
  if (j.is_object()) {
    out += '{';
    bool first = true;
    for (auto it = j.begin(); it != j.end(); ++it) {
      if (!first) out += ", ";
      first = false;
      out += ojson(it.key()).dump(-1, ' ', false, ojson::error_handler_t::replace);
      out += ": ";
      py_dump(it.value(), out);
    }
    out += '}';
  } else if (j.is_array()) {
    out += '[';
    bool first = true;
    for (const auto& e : j) {
      if (!first) out += ", ";
      first = false;
      py_dump(e, out);
    }
    out += ']';
  } else {
    out += j.dump(-1, ' ', false, ojson::error_handler_t::replace);
  }
}

// The length of the longest suffix of text[from..) that is a proper prefix of
// `tag`: bytes that may be the start of a tag still arriving.
size_t partial_overlap(const std::string& text, size_t from, const std::string& tag) {
  const size_t avail = text.size() - from;
  for (size_t k = std::min(tag.size() - 1, avail); k > 0; --k)
    if (text.compare(text.size() - k, k, tag, 0, k) == 0) return k;
  return 0;
}

// One Hermes call body: JSON `{"name": STRING, "arguments": ANY}`. False when
// the body is not that. Both routes use this one rule, so a call the stream
// reports is a call the non-streaming route returns, with the same bytes.
bool read_hermes_body(const std::string& body, ParsedToolCall* out) {
  const ojson j = ojson::parse(body, nullptr, /*allow_exceptions=*/false);
  if (!j.is_object() || !j.contains("name") || !j["name"].is_string() || !j.contains("arguments"))
    return false;
  out->name = j["name"].get<std::string>();
  out->arguments.clear();
  py_dump(j["arguments"], out->arguments);
  return true;
}

ToolParseEvent event(ToolParseEvent::Kind kind, int index, std::string text) {
  ToolParseEvent e;
  e.kind = kind;
  e.index = index;
  e.text = std::move(text);
  return e;
}

// One `<tool_call>` block, read as far as the text allows.
struct Block {
  enum State { kMore, kCall, kBad };
  State state = kMore;
  size_t end = 0;  // kCall, kBad: the first byte after the block
  ParsedToolCall call;
};

// Reads the body of one block, for the formats of has_tool_call_tags. It keeps
// its place between reads, so a growing text is scanned once. With `final` the
// answer is never kMore.
class BlockReader {
 public:
  virtual ~BlockReader() = default;
  virtual void start(size_t body_start) = 0;
  virtual Block read(const std::string& t, bool final) = 0;
};

class HermesBlockReader final : public BlockReader {
 public:
  void start(size_t body_start) override { body_ = close_scan_ = body_start; }

  Block read(const std::string& t, bool final) override {
    Block b;
    const size_t e = t.find(kClose, close_scan_);
    if (e == npos && !final) {
      // The next search starts where a closing tag could still begin.
      close_scan_ = std::max(body_, t.size() - std::min(t.size(), kClose.size() - 1));
      return b;
    }
    // An unterminated last call runs to the end of the text (vLLM's second
    // regex alternative): a reply cut by max_tokens can still hold valid JSON.
    const size_t body_end = e == npos ? t.size() : e;
    b.end = e == npos ? t.size() : e + kClose.size();
    b.state = read_hermes_body(t.substr(body_, body_end - body_), &b.call) ? Block::kCall
                                                                          : Block::kBad;
    return b;
  }

 private:
  size_t body_ = 0;
  size_t close_scan_ = 0;  // no closing tag starts before this offset
};

// --- Qwen XML bodies --------------------------------------------------------

const std::string kFunctionOpen = "<function=";
const std::string kFunctionClose = "</function>";
const std::string kParameterOpen = "<parameter=";
const std::string kParameterClose = "</parameter>";

bool ascii_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

enum class TagAt { kNo, kPartial, kYes };

// Whether `tag` stands at t[at]. kPartial: the text ends inside what may still
// become it.
TagAt tag_at(const std::string& t, size_t at, const std::string& tag) {
  const size_t n = std::min(tag.size(), t.size() - at);
  if (t.compare(at, n, tag, 0, n) != 0) return TagAt::kNo;
  return n == tag.size() ? TagAt::kYes : TagAt::kPartial;
}

const ojson* member(const ojson& j, const std::string& key) {
  if (!j.is_object()) return nullptr;
  const auto it = j.find(key);
  return it == j.end() ? nullptr : &*it;
}

// The JSON types a parameter's schema allows: `type`, the types of `enum`
// values, anyOf / oneOf / allOf, and a `$ref` into the parameters' `$defs` or
// `definitions` (vLLM extract_types_from_schema). `refs` ends a `$ref` cycle.
void schema_types(const ojson& s, const ojson& root, std::set<std::string>& refs,
                  std::set<std::string>& out) {
  if (const ojson* type = member(s, "type")) {
    if (type->is_string()) out.insert(type->get<std::string>());
    if (type->is_array())
      for (const auto& e : *type)
        if (e.is_string()) out.insert(e.get<std::string>());
  }
  if (const ojson* values = member(s, "enum"); values && values->is_array()) {
    for (const auto& v : *values)
      out.insert(v.is_null()             ? "null"
                 : v.is_boolean()        ? "boolean"
                 : v.is_number_integer() ? "integer"
                 : v.is_number()         ? "number"
                 : v.is_array()          ? "array"
                 : v.is_object()         ? "object"
                                         : "string");
  }
  for (const char* key : {"anyOf", "oneOf", "allOf"})
    if (const ojson* choices = member(s, key); choices && choices->is_array())
      for (const auto& choice : *choices) schema_types(choice, root, refs, out);
  if (const ojson* ref = member(s, "$ref"); ref && ref->is_string()) {
    const std::string path = ref->get<std::string>();
    for (const char* table : {"$defs", "definitions"}) {
      const std::string prefix = "#/" + std::string(table) + "/";
      if (path.compare(0, prefix.size(), prefix) != 0 || !refs.insert(path).second) continue;
      if (const ojson* defs = member(root, table))
        if (const ojson* target = member(*defs, path.substr(prefix.size())))
          schema_types(*target, root, refs, out);
    }
  }
}

std::set<std::string> parameter_types(const ojson& tools, const std::string& function,
                                      const std::string& parameter) {
  std::set<std::string> out, refs;
  if (!tools.is_array()) return out;
  for (const auto& tool : tools) {
    const ojson* fn = member(tool, "function");
    const ojson* name = fn ? member(*fn, "name") : nullptr;
    if (!name || !name->is_string() || name->get<std::string>() != function) continue;
    const ojson* params = member(*fn, "parameters");
    const ojson* props = params ? member(*params, "properties") : nullptr;
    if (const ojson* schema = props ? member(*props, parameter) : nullptr)
      schema_types(*schema, *params, refs, out);
    break;
  }
  return out;
}

// A raw value as JSON, by the declared types, tried in vLLM's order (null,
// integer, number, boolean, object, array). No match: the string as written.
ojson typed_value(const std::string& value, const std::set<std::string>& types) {
  if (types.empty()) return value;
  std::string word;  // the value without surrounding space, in lower case
  const size_t a = value.find_first_not_of(" \t\r\n");
  if (a != npos) word = value.substr(a, value.find_last_not_of(" \t\r\n") - a + 1);
  for (char& ch : word)
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
  if (types.count("null") && word == "null") return nullptr;
  // Discarded (no type matches it) for text that is not JSON.
  const ojson j = ojson::parse(value, nullptr, /*allow_exceptions=*/false);
  if (types.count("integer") && j.is_number_integer()) return j;
  if (types.count("number") && j.is_number()) return j;
  if (types.count("boolean")) {
    if (word == "true" || word == "1") return true;
    if (word == "false" || word == "0") return false;
  }
  if (types.count("object") && j.is_object()) return j;
  if (types.count("array") && j.is_array()) return j;
  return value;
}

// The body `<function=N> <parameter=K>V</parameter>... </function>`, with white
// space between the elements. A value ends at the first `</parameter>` that the
// next parameter or `</function>` follows, so a `<`, a partial tag or a lone
// `</parameter>` stays inside it. A block that breaks the shape is bad and runs
// to the next `</tool_call>` at or after the break, else to the end.
class QwenXmlBlockReader final : public BlockReader {
 public:
  explicit QwenXmlBlockReader(ojson tools) : tools_(std::move(tools)) {}

  void start(size_t body_start) override {
    step_ = kFunction;
    at_ = body_start;
    args_ = ojson::object();
  }

  Block read(const std::string& t, bool final) override {
    Block b;
    for (;;) {
      switch (step_) {
        case kFunction: {
          skip_space(t);
          const TagAt open = tag_at(t, at_, kFunctionOpen);
          if (open == TagAt::kPartial) return wait(t, final);
          if (open == TagAt::kNo) {
            fail(at_);
            break;
          }
          at_ += kFunctionOpen.size();
          name_from_ = at_;
          step_ = kFunctionName;
          break;
        }
        case kFunctionName:
        case kParameterName: {
          while (at_ < t.size() && t[at_] != '>' && t[at_] != '<' && t[at_] != '\n') ++at_;
          if (at_ == t.size()) return wait(t, final);
          const std::string name = trimmed(t, name_from_, at_);
          if (t[at_] != '>' || name.empty()) {
            fail(at_);
            break;
          }
          ++at_;
          if (step_ == kFunctionName) {
            function_ = name;
            step_ = kNext;
          } else {
            parameter_ = name;
            value_from_ = scan_ = space_ = at_;
            step_ = kValue;
          }
          break;
        }
        case kNext: {
          skip_space(t);
          const TagAt param = tag_at(t, at_, kParameterOpen);
          const TagAt end = tag_at(t, at_, kFunctionClose);
          if (param == TagAt::kYes) {
            at_ += kParameterOpen.size();
            name_from_ = at_;
            step_ = kParameterName;
          } else if (end == TagAt::kYes) {
            at_ += kFunctionClose.size();
            step_ = kEnd;
          } else if (param == TagAt::kPartial || end == TagAt::kPartial) {
            return wait(t, final);
          } else {
            fail(at_);
          }
          break;
        }
        case kValue:
          if (!read_value(t)) return wait(t, final);
          break;
        case kEnd: {
          skip_space(t);
          const TagAt close = tag_at(t, at_, kClose);
          if (close == TagAt::kNo) {
            fail(at_);
            break;
          }
          if (close == TagAt::kPartial && !final) return b;
          // The function block is complete: a reply that stops before
          // `</tool_call>` still holds the whole call.
          b.state = Block::kCall;
          b.end = close == TagAt::kYes ? at_ + kClose.size() : t.size();
          b.call.name = function_;
          py_dump(args_, b.call.arguments);
          return b;
        }
        case kBroken: {
          const size_t e = t.find(kClose, scan_);
          if (e == npos) {
            if (t.size() >= kClose.size()) scan_ = std::max(scan_, t.size() - kClose.size() + 1);
            return wait(t, final);
          }
          b.state = Block::kBad;
          b.end = e + kClose.size();
          return b;
        }
      }
    }
  }

 private:
  enum Step { kFunction, kFunctionName, kNext, kParameterName, kValue, kEnd, kBroken };

  // More text is needed. When none will come, the block was cut: it is bad and
  // runs to the end.
  static Block wait(const std::string& t, bool final) {
    Block b;
    if (final) {
      b.state = Block::kBad;
      b.end = t.size();
    }
    return b;
  }

  void fail(size_t from) {
    scan_ = from;
    step_ = kBroken;
  }

  void skip_space(const std::string& t) {
    while (at_ < t.size() && ascii_space(t[at_])) ++at_;
  }

  static std::string trimmed(const std::string& t, size_t from, size_t to) {
    while (from < to && ascii_space(t[from])) ++from;
    while (to > from && ascii_space(t[to - 1])) --to;
    return t.substr(from, to - from);
  }

  // Looks at each `<` of the value once. False: more text is needed to decide.
  bool read_value(const std::string& t) {
    for (size_t p = t.find('<', scan_); p != npos; p = t.find('<', p + 1)) {
      scan_ = p;
      const TagAt value_end = tag_at(t, p, kParameterClose);
      const TagAt function_end = tag_at(t, p, kFunctionClose);
      // A parameter that opens a line inside a value: its `</parameter>` is missing.
      const TagAt next_open =
          p > value_from_ && t[p - 1] == '\n' ? tag_at(t, p, kParameterOpen) : TagAt::kNo;
      if (next_open == TagAt::kYes) {
        fail(p);
        return true;
      }
      if (value_end == TagAt::kPartial || function_end == TagAt::kPartial ||
          next_open == TagAt::kPartial)
        return false;
      if (value_end == TagAt::kNo && function_end == TagAt::kNo) continue;
      // What follows the closing tag decides it. `space_` keeps the white
      // space already passed, so a long run is read once.
      size_t after = std::max(
          space_, p + (value_end == TagAt::kYes ? kParameterClose : kFunctionClose).size());
      while (after < t.size() && ascii_space(t[after])) ++after;
      space_ = after;
      const TagAt call_close = tag_at(t, after, kClose);
      if (function_end == TagAt::kYes) {
        if (call_close == TagAt::kPartial) return false;
        if (call_close == TagAt::kNo) continue;  // `</function>` as part of the value
        fail(after);  // the block closed with `</parameter>` missing
        return true;
      }
      const TagAt next = tag_at(t, after, kParameterOpen);
      const TagAt end = tag_at(t, after, kFunctionClose);
      const TagAt reopen = tag_at(t, after, kOpen);
      if (next == TagAt::kYes || end == TagAt::kYes) {
        commit(t, p);
        at_ = after;
        step_ = kNext;
        return true;
      }
      if (call_close == TagAt::kYes || reopen == TagAt::kYes) {
        fail(after);  // the block closed with `</function>` missing
        return true;
      }
      if (next == TagAt::kPartial || end == TagAt::kPartial || call_close == TagAt::kPartial ||
          reopen == TagAt::kPartial)
        return false;
    }
    scan_ = t.size();
    return false;
  }

  void commit(const std::string& t, size_t value_to) {
    size_t from = value_from_;
    // One newline at each end belongs to the format.
    if (from < value_to && t[from] == '\n') ++from;
    if (value_to > from && t[value_to - 1] == '\n') --value_to;
    args_[parameter_] = typed_value(t.substr(from, value_to - from),
                                    parameter_types(tools_, function_, parameter_));
  }

  const ojson tools_;
  Step step_ = kFunction;
  size_t at_ = 0;          // the next structural byte
  size_t name_from_ = 0;   // where the open name began
  size_t value_from_ = 0;  // where the open value began
  size_t scan_ = 0;        // no tag that matters starts before this offset
  size_t space_ = 0;       // white space after a candidate tag is read up to here
  std::string function_, parameter_;
  ojson args_;
};

// nullptr for a format that does not use the `<tool_call>` tags.
std::unique_ptr<BlockReader> make_block_reader(ToolFormat format, const ojson& tools) {
  if (format == ToolFormat::kHermes) return std::make_unique<HermesBlockReader>();
  if (format == ToolFormat::kQwenXml) return std::make_unique<QwenXmlBlockReader>(tools);
  return nullptr;
}

class TaggedToolCallParser final : public ToolCallParser {
 public:
  explicit TaggedToolCallParser(std::unique_ptr<BlockReader> reader) : reader_(std::move(reader)) {}

  std::vector<ToolParseEvent> feed(const std::string& t, bool final) override {
    std::vector<ToolParseEvent> ev;
    for (;;) {
      if (!in_call_) {
        const size_t p = t.find(kOpen, pos_);
        if (p == npos) {
          // Hold back a tail that may be the start of the opening tag.
          const size_t hold = final ? 0 : partial_overlap(t, pos_, kOpen);
          text(ev, t, pos_, t.size() - hold);
          pos_ = t.size() - hold;
          break;
        }
        text(ev, t, pos_, p);
        pos_ = p;
        in_call_ = true;
        reader_->start(p + kOpen.size());
      }
      // The body is held until the reader has decided it: only then can it be
      // validated, and an event is never taken back.
      Block b = reader_->read(t, final);
      if (b.state == Block::kMore) break;
      if (b.state == Block::kCall) {
        ev.push_back(event(ToolParseEvent::kCallStart, index_, std::move(b.call.name)));
        ev.push_back(event(ToolParseEvent::kCallArgs, index_, std::move(b.call.arguments)));
        ev.push_back(event(ToolParseEvent::kCallEnd, index_, ""));
        ++index_;
      } else {
        // Not a call: the span goes out as content, tags included, so nothing
        // the model wrote is lost.
        ev.push_back(event(ToolParseEvent::kText, -1, t.substr(pos_, b.end - pos_)));
      }
      in_call_ = false;
      pos_ = b.end;
    }
    return ev;
  }

 private:
  // Text outside a call. Before the first reported call it is content; after
  // one it is dropped, as parse_tagged keeps only the text before the first call.
  void text(std::vector<ToolParseEvent>& ev, const std::string& t, size_t from, size_t to) const {
    if (to > from && index_ == 0)
      ev.push_back(event(ToolParseEvent::kText, -1, t.substr(from, to - from)));
  }

  std::unique_ptr<BlockReader> reader_;
  size_t pos_ = 0;        // text before this offset is decided
  bool in_call_ = false;  // t[pos_] starts an open tag whose body is still held
  int index_ = 0;         // calls reported so far
};

bool harmony_function_call(const HarmonyMessage& m) {
  return m.channel == "commentary" && m.recipient.size() > kHarmonyFunctions.size() &&
         m.recipient.compare(0, kHarmonyFunctions.size(), kHarmonyFunctions) == 0;
}

// A message still growing may end in the first bytes of its terminator
// (`<|c` of `<|call|>`). They are not arguments. Same rule as harmony_view.
std::string harmony_body(const HarmonyMessage& m, bool final) {
  std::string body = m.content;
  if (m.stop.empty() && !final) {
    const size_t lt = body.rfind("<|");
    if (lt != npos && body.find("|>", lt) == npos) body.resize(lt);
    else if (!body.empty() && body.back() == '<') body.pop_back();
  }
  return body;
}

class HarmonyToolCallParser final : public ToolCallParser {
 public:
  std::vector<ToolParseEvent> feed(const std::string& t, bool final) override {
    std::vector<ToolParseEvent> ev;
    const HarmonyView v = harmony_view(t);
    if (v.content.size() > sent_content_) {
      ev.push_back(event(ToolParseEvent::kText, -1, v.content.substr(sent_content_)));
      sent_content_ = v.content.size();
    }
    size_t k = 0;
    for (const HarmonyMessage& m : HarmonyStreamSplitter().split(t)) {
      if (!harmony_function_call(m)) continue;
      if (k == args_sent_.size()) {
        ev.push_back(event(ToolParseEvent::kCallStart, static_cast<int>(k),
                           m.recipient.substr(kHarmonyFunctions.size())));
        args_sent_.push_back(0);
      }
      const std::string body = harmony_body(m, final);
      if (body.size() > args_sent_[k]) {
        ev.push_back(
            event(ToolParseEvent::kCallArgs, static_cast<int>(k), body.substr(args_sent_[k])));
        args_sent_[k] = body.size();
      }
      if ((!m.stop.empty() || final) && k == ended_) {
        ev.push_back(event(ToolParseEvent::kCallEnd, static_cast<int>(k), ""));
        ++ended_;
      }
      ++k;
    }
    return ev;
  }

 private:
  size_t sent_content_ = 0;
  std::vector<size_t> args_sent_;  // one entry per call started
  size_t ended_ = 0;
};

// The whole reply of a `<tool_call>` format.
ToolParseResult parse_tagged(BlockReader& reader, const std::string& text) {
  ToolParseResult r;
  const size_t first = text.find(kOpen);
  if (first == npos) {
    r.content = text;
    return r;
  }
  for (size_t p = first; p != npos;) {
    reader.start(p + kOpen.size());
    Block b = reader.read(text, /*final=*/true);
    if (b.state != Block::kCall) {
      // All or nothing, as vLLM: a client must not run half of a reply.
      r.calls.clear();
      r.content = text;
      return r;
    }
    r.calls.push_back(std::move(b.call));
    p = text.find(kOpen, b.end);
  }
  r.content = text.substr(0, first);
  return r;
}

ToolParseResult parse_harmony(const std::string& text) {
  ToolParseResult r;
  r.content = harmony_view(text).content;
  for (const HarmonyMessage& m : HarmonyStreamSplitter().split(text)) {
    if (!harmony_function_call(m)) continue;
    ParsedToolCall c;
    c.name = m.recipient.substr(kHarmonyFunctions.size());
    c.arguments = harmony_body(m, /*final=*/true);
    r.calls.push_back(std::move(c));
  }
  return r;
}

}  // namespace

const char* tool_format_name(ToolFormat f) {
  switch (f) {
    case ToolFormat::kHermes: return "hermes";
    case ToolFormat::kHarmony: return "harmony";
    case ToolFormat::kDeepseekV4: return "deepseek_v4";
    case ToolFormat::kQwenXml: return "qwen_xml";
    case ToolFormat::kNone: break;
  }
  return "none";
}

namespace {

// True when `src` names `key` as a quoted JSON key: "key", 'key' or \"key\"
// (a template kept inside a double-quoted Jinja string escapes its quotes).
bool names_json_key(const std::string& src, const std::string& key) {
  return src.find("\"" + key + "\"") != npos || src.find("'" + key + "'") != npos ||
         src.find("\"" + key + "\\\"") != npos;
}

const std::string kDsmlMark = "｜DSML｜";

bool jinja_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

bool jinja_name_char(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

size_t skip_space(const std::string& s, size_t i) {
  while (i < s.size() && jinja_space(s[i])) ++i;
  return i;
}

// The variables a template sets to exactly the DSML marker:
// `{% set dsml_token = '｜DSML｜' %}`. A value with anything else in it, a space
// included, is not the marker and is left out.
std::vector<std::string> dsml_variables(const std::string& s) {
  std::vector<std::string> names;
  for (size_t p = s.find(kDsmlMark); p != npos; p = s.find(kDsmlMark, p + kDsmlMark.size())) {
    const size_t after = p + kDsmlMark.size();
    if (p == 0 || after >= s.size()) continue;
    const char q = s[p - 1];
    if ((q != '\'' && q != '"') || s[after] != q) continue;
    size_t i = p - 1;  // walk back over `set NAME = `
    while (i > 0 && jinja_space(s[i - 1])) --i;
    if (i == 0 || s[i - 1] != '=') continue;
    --i;
    while (i > 0 && jinja_space(s[i - 1])) --i;
    const size_t end = i;
    while (i > 0 && jinja_name_char(s[i - 1])) --i;
    const size_t begin = i;
    while (i > 0 && jinja_space(s[i - 1])) --i;
    if (begin == end || i == begin || i < 3 || s.compare(i - 3, 3, "set") != 0) continue;
    std::string name = s.substr(begin, end - begin);
    if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(std::move(name));
  }
  return names;
}

// The end of one of `names` starting at `i`, or npos.
size_t match_name(const std::string& s, size_t i, const std::vector<std::string>& names) {
  size_t e = i;
  while (e < s.size() && jinja_name_char(s[e])) ++e;
  if (e == i) return npos;
  for (const std::string& n : names)
    if (n.size() == e - i && s.compare(i, n.size(), n) == 0) return e;
  return npos;
}

// The template with each use of a DSML variable replaced by the marker, so a
// tag built from the variable reads like a literal one:
//   `<{{ dsml_token }}invoke`          -> `<｜DSML｜invoke`
//   `'<' + dsml_token + 'invoke`       -> `'<｜DSML｜invoke`   (`~` as well)
//   `'...>\n' + '<...`                 -> `'...>\n<...`
// `{{-` and `-}}` drop the white space beside them, as Jinja does.
std::string expand_dsml(const std::string& s) {
  const std::vector<std::string> names = dsml_variables(s);
  std::string out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    if (s.compare(i, 2, "{{") == 0) {
      size_t j = i + 2;
      const bool trim_left = j < s.size() && s[j] == '-';
      if (trim_left) ++j;
      const size_t e = match_name(s, skip_space(s, j), names);
      if (e != npos) {
        j = skip_space(s, e);
        const bool trim_right = j < s.size() && s[j] == '-';
        if (trim_right) ++j;
        if (s.compare(j, 2, "}}") == 0) {
          if (trim_left)
            while (!out.empty() && jinja_space(out.back())) out.pop_back();
          out += kDsmlMark;
          i = trim_right ? skip_space(s, j + 2) : j + 2;
          continue;
        }
      }
    } else if ((s[i] == '\'' || s[i] == '"') && (i == 0 || s[i - 1] != '\\')) {
      size_t j = skip_space(s, i + 1);
      if (j < s.size() && (s[j] == '+' || s[j] == '~')) {
        j = skip_space(s, j + 1);
        const size_t e = match_name(s, j, names);
        size_t next = j;
        if (e != npos) {
          next = skip_space(s, e);
          next = next < s.size() && (s[next] == '+' || s[next] == '~') ? skip_space(s, next + 1) : npos;
        }
        if (next < s.size() && (s[next] == '\'' || s[next] == '"')) {
          if (e != npos) out += kDsmlMark;
          i = next + 1;
          continue;
        }
      }
    }
    out += s[i++];
  }
  return out;
}

// True when the template shows a tool block in the exact form the DSML parser
// reads (dsv4_chat.cpp: kTcStart, kSepInvoke, match_invoke_name):
// `<｜DSML｜tool_calls>`, one newline, `<｜DSML｜invoke name="`. The newline and
// the quote may be written as the escapes `\n` and `\"` of a Jinja string.
bool shows_dsml_tool_block(const std::string& source) {
  if (source.find(kDsmlMark) == npos) return false;
  static const std::string kCalls = "<" + kDsmlMark + "tool_calls>";
  static const std::string kInvoke = "<" + kDsmlMark + "invoke name=";
  const std::string s = expand_dsml(source);
  for (size_t p = s.find(kCalls); p != npos; p = s.find(kCalls, p + 1)) {
    size_t i = p + kCalls.size();
    if (s.compare(i, 1, "\n") == 0) i += 1;
    else if (s.compare(i, 2, "\\n") == 0) i += 2;
    else continue;
    if (s.compare(i, kInvoke.size(), kInvoke) != 0) continue;
    i += kInvoke.size();
    if (s.compare(i, 1, "\"") == 0 || s.compare(i, 2, "\\\"") == 0) return true;
  }
  return false;
}

// White space as a template source writes it: real, or the escapes `\n`, `\r`
// and `\t` of a Jinja string.
size_t skip_source_space(const std::string& s, size_t i) {
  for (;;) {
    if (i < s.size() && jinja_space(s[i])) ++i;
    else if (i + 1 < s.size() && s[i] == '\\' && (s[i + 1] == 'n' || s[i + 1] == 'r' || s[i + 1] == 't'))
      i += 2;
    else return i;
  }
}

// True when the template shows the Qwen XML block: `<tool_call>`, `<function=`.
bool shows_qwen_xml_block(const std::string& s) {
  for (size_t p = s.find(kOpen); p != npos; p = s.find(kOpen, p + 1)) {
    const size_t i = skip_source_space(s, p + kOpen.size());
    if (s.compare(i, kFunctionOpen.size(), kFunctionOpen) == 0) return true;
  }
  return false;
}

// True when the template shows the Hermes block: `<tool_call>`, `{"name"`. The
// brace may be doubled and the quotes escaped (Qwen2.5 writes `{{\"name\"`).
bool shows_json_block(const std::string& s) {
  for (size_t p = s.find(kOpen); p != npos; p = s.find(kOpen, p + 1)) {
    size_t i = skip_source_space(s, p + kOpen.size());
    if (i >= s.size() || s[i] != '{') continue;
    while (i < s.size() && s[i] == '{') ++i;
    i = skip_source_space(s, i);
    if (i < s.size() && s[i] == '\\') ++i;
    if (s.compare(i, 5, "\"name") == 0 || s.compare(i, 5, "'name") == 0) return true;
  }
  return false;
}

}  // namespace

ToolFormat detect_tool_format(bool harmony_tokenizer, const std::string& template_source) {
  if (harmony_tokenizer) return ToolFormat::kHarmony;
  const std::string& s = template_source;
  // A Jinja template may show DeepSeek's DSML tool block, literally or built
  // from a variable. Only the form the parser reads counts: any other DSML
  // form (a space after the marker, another block name) would come back as raw
  // markup in `content`, so it keeps the 400. UNMEASURED: checked against
  // synthetic templates only; DeepSeek-V4.1's own template is untested.
  if (shows_dsml_tool_block(s)) return ToolFormat::kDeepseekV4;
  if (s.find(kOpen) == npos || s.find(kClose) == npos) return ToolFormat::kNone;
  // The tags alone do not name the body. GLM-4.6 puts
  // `NAME<arg_key>K</arg_key><arg_value>V</arg_value>` between them, which no
  // parser here reads: kNone, and its tools request gets the 400.
  if (s.find("<arg_key>") != npos) return ToolFormat::kNone;
  // Qwen3-Coder and Qwen3.5 put `<function=NAME><parameter=K>V</parameter>
  // </function>` between them. A template that also shows a JSON body does not
  // say which one the model writes: kNone.
  if (s.find(kFunctionOpen) != npos)
    return shows_qwen_xml_block(s) && !shows_json_block(s) ? ToolFormat::kQwenXml
                                                           : ToolFormat::kNone;
  // A Hermes template shows the model the JSON body: the keys "name" and
  // "arguments". UNMEASURED: this text rule is checked against the Qwen3,
  // Qwen3-Coder and GLM-4.6 template sources, not against a served checkpoint.
  if (!names_json_key(s, "name") || !names_json_key(s, "arguments")) return ToolFormat::kNone;
  return ToolFormat::kHermes;
}

ToolFormat detect_tool_format(bool harmony_tokenizer, const std::string& template_source,
                              bool deepseek_v4_chat) {
  if (deepseek_v4_chat) return ToolFormat::kDeepseekV4;
  return detect_tool_format(harmony_tokenizer, template_source);
}

void check_tool_request(const ChatCompletionRequest& r, ToolFormat format) {
  if (!r.tools_active()) return;
  if (format == ToolFormat::kNone)
    throw std::invalid_argument(
        "this model declares no tool-call format this server can parse: its chat template does not "
        "tell the model to write <tool_call>{\"name\", \"arguments\"}</tool_call> JSON, a "
        "<tool_call><function=...> block or a "
        "<｜DSML｜tool_calls> block in DeepSeek-V4's form, and its "
        "tokenizer is not a Harmony tokenizer. A request with `tools` "
        "cannot be served; omit `tools` or send `tool_choice`: \"none\".");
  if (tool_choice_forced(r) && format == ToolFormat::kHarmony)
    throw std::invalid_argument(
        "`tool_choice` \"required\" and a named function are not served for a Harmony model: this "
        "server forces a tool call with a JSON grammar, and a Harmony reply must be channel markup. "
        "Send `tool_choice`: \"auto\" or \"none\".");
  // DeepSeek-V4 refused a forced choice before the grammar route existed,
  // and no test or run has served the pair since. It stays refused until one does: the grammar
  // would start at token 0, ahead of the `</think>` block a thinking reply opens with.
  if (tool_choice_forced(r) && format == ToolFormat::kDeepseekV4)
    throw std::invalid_argument(
        "`tool_choice` \"required\" and a named function are not served for a DeepSeek-V4 model "
        "yet: the forced-choice grammar is untested with this model's reply format. "
        "Send `tool_choice`: \"auto\" or \"none\".");
}

void check_structured_output_request(const ChatCompletionRequest& r, ToolFormat format) {
  if (!r.grammar.active()) return;
  // A Harmony reply is served: its grammar starts at the final channel (GrammarState::
  // constrain_answer_only), so the reasoning before it is free text.
  if (format == ToolFormat::kDeepseekV4 && dsv4_options_from_request(r).thinking)
    throw std::invalid_argument(
        "`response_format` and `structured_outputs` are not served for a DeepSeek-V4 request in "
        "thinking mode on this server: the grammar constrains the reply from its first token, "
        "and a thinking reply opens with its reasoning, so the JSON would not land in "
        "`content`. Send `chat_template_kwargs`: {\"thinking\": false} (or `reasoning_effort`: "
        "\"none\"), or omit the constraint.");
}

ToolParseResult parse_tool_calls(ToolFormat format, const std::string& text,
                                 const ojson& tools) {
  switch (format) {
    case ToolFormat::kHermes:
    case ToolFormat::kQwenXml: return parse_tagged(*make_block_reader(format, tools), text);
    case ToolFormat::kHarmony: return parse_harmony(text);
    case ToolFormat::kDeepseekV4: return parse_dsv4_tool_calls(text);
    case ToolFormat::kNone: break;
  }
  ToolParseResult r;
  r.content = text;
  return r;
}

std::unique_ptr<ToolCallParser> make_tool_call_parser(ToolFormat format, const ojson& tools) {
  switch (format) {
    case ToolFormat::kHermes:
    case ToolFormat::kQwenXml:
      return std::make_unique<TaggedToolCallParser>(make_block_reader(format, tools));
    case ToolFormat::kHarmony: return std::make_unique<HarmonyToolCallParser>();
    case ToolFormat::kDeepseekV4: return make_dsv4_tool_call_parser();
    case ToolFormat::kNone: break;
  }
  return nullptr;
}

std::string make_tool_call_id() {
  thread_local std::mt19937_64 gen{std::random_device{}()};
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(gen()));
  return std::string("chatcmpl-tool-") + buf;
}

ojson tool_calls_json(const std::vector<ParsedToolCall>& calls, bool parallel) {
  ojson out = ojson::array();
  for (const ParsedToolCall& c : calls) {
    ojson fn = ojson::object();
    fn["name"] = c.name;
    fn["arguments"] = c.arguments;
    ojson tc = ojson::object();
    tc["id"] = make_tool_call_id();
    tc["type"] = "function";
    tc["function"] = std::move(fn);
    out.push_back(std::move(tc));
    if (!parallel) break;
  }
  return out;
}

size_t hermes_content_holdback_bytes() { return kOpen.size() - 1; }

StreamTextFilter::StreamTextFilter(std::shared_ptr<const std::vector<std::string>> strip)
    : strip_(std::move(strip)) {}

std::string StreamTextFilter::push(const std::string& fragment, bool final) {
  if (!strip_ || strip_->empty()) return fragment;
  held_ += fragment;
  size_t hold = 0;
  for (const std::string& sp : *strip_) {
    if (sp.empty()) continue;
    for (size_t p = held_.find(sp); p != npos; p = held_.find(sp, p)) held_.erase(p, sp.size());
  }
  if (!final)
    for (const std::string& sp : *strip_)
      if (!sp.empty()) hold = std::max(hold, partial_overlap(held_, 0, sp));
  std::string out = held_.substr(0, held_.size() - hold);
  held_.erase(0, held_.size() - hold);
  return out;
}

ToolStream::ToolStream(ToolFormat format, bool parallel,
                       std::shared_ptr<const std::vector<std::string>> strip, const ojson& tools)
    : parser_(make_tool_call_parser(format, tools)),
      filter_(std::move(strip)),
      parallel_(parallel) {}

ToolStreamDelta ToolStream::push(const std::string& new_text, bool final) {
  ToolStreamDelta d;
  text_ += new_text;
  std::string content;
  if (parser_) {
    for (ToolParseEvent& e : parser_->feed(text_, final)) {
      if (e.kind == ToolParseEvent::kText) {
        content += e.text;
        continue;
      }
      if (e.kind == ToolParseEvent::kCallEnd) continue;  // a chunk has no end marker for a call
      if (!parallel_ && e.index != 0) continue;
      json entry = json::object();
      if (e.kind == ToolParseEvent::kCallStart) {
        entry["id"] = make_tool_call_id();
        entry["type"] = "function";
        entry["index"] = e.index;
        entry["function"] = {{"name", std::move(e.text)}};
        ++calls_sent_;
      } else {
        entry["index"] = e.index;
        entry["function"] = {{"arguments", std::move(e.text)}};
      }
      if (d.tool_calls.is_null()) d.tool_calls = json::array();
      d.tool_calls.push_back(std::move(entry));
    }
  } else {
    content = new_text;
  }
  d.content = filter_.push(content, final);
  return d;
}

// --- Forced tool choice -------------------------------------------

namespace {

// vLLM _params_or_empty_object: missing, null or empty parameters still
// constrain the arguments to a JSON object.
ojson params_or_empty_object(const ojson& fn) {
  auto it = fn.find("parameters");
  if (it == fn.end() || it->is_null() || it->empty())
    return ojson{{"type", "object"}, {"properties", ojson::object()}};
  return *it;
}

// One element of a "required" reply: {"name": STRING, "parameters": OBJECT |
// null | absent} (vLLM validates it as a FunctionDefinition).
bool read_required_element(const ojson& e, ParsedToolCall* out) {
  if (!e.is_object()) return false;
  auto name = e.find("name");
  if (name == e.end() || !name->is_string()) return false;
  auto params = e.find("parameters");
  if (params != e.end() && !params->is_object() && !params->is_null()) return false;
  out->name = name->get<std::string>();
  out->arguments.clear();
  py_dump(params == e.end() ? ojson() : *params, out->arguments);
  return true;
}

bool only_whitespace(const std::string& s) {
  // Python's str.strip() set for ASCII: space, \t, \n, \v, \f, \r.
  return s.find_first_not_of(" \t\n\v\f\r") == npos;
}

json forced_entry(int index, const std::string& name, const std::string& arguments) {
  json fn = {{"name", name}, {"arguments", arguments}};
  return json{{"id", make_tool_call_id()}, {"type", "function"}, {"index", index},
              {"function", std::move(fn)}};
}

}  // namespace

ojson forced_tool_schema(const ChatCompletionRequest& r) {
  if (r.tool_choice == ToolChoice::kNamed) {
    for (const auto& t : r.tools)
      if (t["function"]["name"].get<std::string>() == r.tool_choice_name)
        return params_or_empty_object(t["function"]);
    // from_json already matched the name against `tools`.
    throw std::invalid_argument("Tool '" + r.tool_choice_name + "' has not been passed in `tools`.");
  }
  ojson any_of = ojson::array();
  ojson defs = ojson::object();
  for (const auto& t : r.tools) {
    const ojson& fn = t["function"];
    const std::string name = fn["name"].get<std::string>();
    ojson params = params_or_empty_object(fn);
    if (auto d = params.find("$defs"); d != params.end()) {
      if (!d->is_object())
        throw std::invalid_argument("`$defs` in the parameters of tool '" + name +
                                    "' must be an object.");
      for (auto it = d->begin(); it != d->end(); ++it) {
        auto seen = defs.find(it.key());
        if (seen != defs.end() && *seen != it.value())
          throw std::invalid_argument("Tool definition '" + it.key() +
                                      "' has multiple schemas, which is not supported.");
        defs[it.key()] = it.value();
      }
      params.erase("$defs");
    }
    ojson props = ojson::object();
    props["name"] = ojson{{"type", "string"}, {"enum", ojson::array({name})}};
    props["parameters"] = std::move(params);
    ojson one = ojson::object();
    one["properties"] = std::move(props);
    one["required"] = ojson::array({"name", "parameters"});
    any_of.push_back(std::move(one));
  }
  ojson schema = ojson::object();
  schema["type"] = "array";
  schema["minItems"] = 1;
  schema["items"] = ojson{{"type", "object"}, {"anyOf", std::move(any_of)}};
  if (!r.parallel_tool_calls) schema["maxItems"] = 1;
  if (!defs.empty()) schema["$defs"] = std::move(defs);
  return schema;
}

GrammarSpec forced_tool_grammar(const ChatCompletionRequest& r) {
  GrammarSpec g;
  g.kind = GrammarSpec::Kind::kJsonSchema;
  g.text = forced_tool_schema(r).dump();
  return g;
}

ToolParseResult parse_forced_tool_calls(ToolChoice choice, const std::string& name,
                                        const std::string& text) {
  ToolParseResult r;  // content stays ""
  if (choice == ToolChoice::kNamed) {
    if (!only_whitespace(text)) r.calls.push_back({name, text});
    return r;
  }
  const ojson j = ojson::parse(text, nullptr, /*allow_exceptions=*/false);
  if (!j.is_array()) return r;
  for (const auto& e : j) {
    ParsedToolCall c;
    if (!read_required_element(e, &c)) {
      r.calls.clear();  // vLLM validates the whole list: one bad element, no call
      return r;
    }
    r.calls.push_back(std::move(c));
  }
  return r;
}

ForcedToolStream::ForcedToolStream(ToolChoice choice, std::string name, bool parallel)
    : choice_(choice), name_(std::move(name)), parallel_(parallel) {}

ToolStreamDelta ForcedToolStream::push(const std::string& new_text, bool /*final*/) {
  ToolStreamDelta out;
  if (choice_ == ToolChoice::kNamed) {
    if (new_text.empty()) return out;
    json entry;
    if (calls_sent_ == 0) {
      entry = forced_entry(0, name_, new_text);
      calls_sent_ = 1;
    } else {
      entry = json{{"index", 0}, {"function", json{{"arguments", new_text}}}};
    }
    out.tool_calls = json::array({std::move(entry)});
    return out;
  }
  // required: find the elements of the top-level array that closed in new_text.
  text_ += new_text;
  for (; pos_ < text_.size() && !done_; ++pos_) {
    const char ch = text_[pos_];
    if (in_string_) {
      if (escaped_) escaped_ = false;
      else if (ch == '\\') escaped_ = true;
      else if (ch == '"') in_string_ = false;
      continue;
    }
    if (ch == '"') {
      if (depth_ == 0) done_ = true;  // not an array
      else in_string_ = true;
    } else if (ch == '{' || ch == '[') {
      if ((depth_ == 0 && ch != '[') || (depth_ == 1 && ch != '{')) {
        done_ = true;  // not an array of objects: the non-streaming route has no call either
        break;
      }
      if (depth_ == 1) elem_start_ = pos_;
      ++depth_;
    } else if (ch == '}' || ch == ']') {
      --depth_;
      if (depth_ <= 0) {
        done_ = true;  // the array closed
      } else if (depth_ == 1) {
        const ojson e = ojson::parse(text_.begin() + static_cast<std::ptrdiff_t>(elem_start_),
                                     text_.begin() + static_cast<std::ptrdiff_t>(pos_ + 1),
                                     nullptr, /*allow_exceptions=*/false);
        ParsedToolCall c;
        if (read_required_element(e, &c)) {
          if (parallel_ || index_ == 0) {
            if (out.tool_calls.is_null()) out.tool_calls = json::array();
            out.tool_calls.push_back(forced_entry(index_, c.name, c.arguments));
            ++calls_sent_;
          }
          ++index_;
        } else {
          done_ = true;  // the non-streaming route rejects the whole array
        }
      }
    }
  }
  return out;
}

std::string python_json_dumps(const ojson& value) {
  std::string out;
  py_dump(value, out);
  return out;
}

void strip_special_texts(std::string& s, const std::vector<std::string>& specials,
                         const std::vector<std::string>& keep) {
  for (const std::string& sp : specials) {
    if (sp.empty() || std::find(keep.begin(), keep.end(), sp) != keep.end()) continue;
    for (size_t p = s.find(sp); p != npos; p = s.find(sp, p)) s.erase(p, sp.size());
  }
}

}  // namespace server
}  // namespace tnd
