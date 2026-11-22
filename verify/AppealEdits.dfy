// Lecture 8, made literal: the deterministic half of Appealio's repair loop, written and verified in Dafny.
//
// The LLM repairer (appealio/verify.py: repair) returns find/replace EDITS plus an optional missing section.
// Everything after that is deterministic and is this module, compiled to Python (verify/py/) and used in
// place of verify.apply_edits:
//   ApplyEdits     each edit replaces the FIRST occurrence of its `find` span (Python str.replace(f, r, 1));
//                  an empty or absent `find` is counted as failed and changes nothing.
//                  Frame (the spec's "nothing outside your edits changes"): proven step by step -- every
//                  intermediate letter differs from the previous one only inside the matched span.
//                  E7 (repair frame, Dafny `modifies`): with guard = true an edit is rejected if it would make
//                  any protected (unflagged) citation disappear, so every protected citation present in the
//                  input is still present in the output -- proven, not tested.
//   InsertSection  puts a missing section before the last closing line (sincerely / respectfully / thank you /
//                  regards at a line start), as verify.apply_edits does.
//   Normalize      collapses runs of >= 3 newlines to 2, then deletes spaces/tabs before a newline; proven to
//                  delete only whitespace (the non-whitespace content is unchanged).
// Verify:  dafny verify verify/AppealEdits.dfy
// Compile: dafny translate py verify/AppealEdits.dfy --output verify/py/AppealEdits

module AppealEdits {

  datatype Edit = Edit(find: string, repl: string)

  // ---------------------------------------------------------------- matching
  ghost predicate MatchAt(s: string, i: int, pat: string) {
    0 <= i && i + |pat| <= |s| && s[i..i + |pat|] == pat
  }

  ghost predicate Contains(s: string, pat: string) {
    exists i :: MatchAt(s, i, pat)
  }

  ghost predicate FirstMatch(s: string, i: int, pat: string) {
    MatchAt(s, i, pat) && forall j :: 0 <= j < i ==> !MatchAt(s, j, pat)
  }

  method FindFirst(s: string, pat: string) returns (idx: int)
    ensures idx >= -1
    ensures idx == -1 || FirstMatch(s, idx, pat)
    ensures idx == -1 <==> !Contains(s, pat)
  {
    var i := 0;
    while i + |pat| <= |s|
      invariant 0 <= i
      invariant forall j :: 0 <= j < i ==> !MatchAt(s, j, pat)
    {
      if s[i..i + |pat|] == pat {
        return i;
      }
      i := i + 1;
    }
    return -1;
  }

  method ContainsM(s: string, pat: string) returns (b: bool)
    ensures b == Contains(s, pat)
  {
    var i := FindFirst(s, pat);
    b := i >= 0;
  }

  // ---------------------------------------------------------------- one edit (Python: body.replace(find, repl, 1))
  ghost predicate SpanSubst(a: string, b: string, e: Edit) {
    exists i :: FirstMatch(a, i, e.find) && b == a[..i] + e.repl + a[i + |e.find|..]
  }

  method ReplaceFirst(s: string, e: Edit) returns (t: string, idx: int)
    ensures idx >= -1
    ensures idx == -1 <==> (|e.find| == 0 || !Contains(s, e.find))
    ensures idx == -1 ==> t == s
    ensures idx >= 0 ==> FirstMatch(s, idx, e.find) && t == s[..idx] + e.repl + s[idx + |e.find|..]
    ensures idx >= 0 ==> SpanSubst(s, t, e)
    // frame: the text before and after the matched span is byte-identical
    ensures idx >= 0 ==> t[..idx] == s[..idx] && t[idx + |e.repl|..] == s[idx + |e.find|..]
  {
    if |e.find| == 0 {
      return s, -1;
    }
    idx := FindFirst(s, e.find);
    if idx == -1 {
      return s, -1;
    }
    t := s[..idx] + e.repl + s[idx + |e.find|..];
    assert t[..idx] == s[..idx];
    assert t[idx + |e.repl|..] == s[idx + |e.find|..];
  }

  // ---------------------------------------------------------------- all edits, with the E7 guard
  method Preserved(before: string, after: string, protected: seq<string>) returns (ok: bool)
    ensures ok <==> forall p :: p in protected && Contains(before, p) ==> Contains(after, p)
  {
    var k := 0;
    while k < |protected|
      invariant 0 <= k <= |protected|
      invariant forall q :: q in protected[..k] && Contains(before, q) ==> Contains(after, q)
    {
      var inB := ContainsM(before, protected[k]);
      var inA := ContainsM(after, protected[k]);
      if inB && !inA {
        assert protected[k] in protected;
        return false;
      }
      assert protected[..k + 1] == protected[..k] + [protected[k]];
      k := k + 1;
    }
    assert protected[..k] == protected;
    return true;
  }

  method ApplyEdits(body: string, edits: seq<Edit>, protected: seq<string>, guard: bool)
    returns (out: string, applied: nat, failed: nat, rejected: nat, ghost trace: seq<string>)
    ensures applied + failed + rejected == |edits|
    ensures !guard ==> rejected == 0
    // whole-sequence frame: each edit changed at most one occurrence of its own find span and nothing else
    ensures |trace| == |edits| + 1 && trace[0] == body && trace[|edits|] == out
    ensures forall k :: 0 <= k < |edits| ==> trace[k + 1] == trace[k] || SpanSubst(trace[k], trace[k + 1], edits[k])
    // E7: no protected citation present in the input is lost
    ensures guard ==> forall p :: p in protected && Contains(body, p) ==> Contains(out, p)
  {
    out, applied, failed, rejected := body, 0, 0, 0;
    trace := [body];
    var k := 0;
    while k < |edits|
      invariant 0 <= k <= |edits|
      invariant applied + failed + rejected == k
      invariant !guard ==> rejected == 0
      invariant |trace| == k + 1 && trace[0] == body && trace[k] == out
      invariant forall j :: 0 <= j < k ==> trace[j + 1] == trace[j] || SpanSubst(trace[j], trace[j + 1], edits[j])
      invariant guard ==> forall p :: p in protected && Contains(body, p) ==> Contains(out, p)
    {
      var t, idx := ReplaceFirst(out, edits[k]);
      ghost var prev := out;
      ghost var oldTrace := trace;
      if idx == -1 {
        failed := failed + 1;
      } else {
        var ok := true;
        if guard {
          ok := Preserved(out, t, protected);
        }
        if ok {
          assert SpanSubst(prev, t, edits[k]);
          out := t;
          applied := applied + 1;
        } else {
          rejected := rejected + 1;
        }
      }
      assert out == prev || SpanSubst(prev, out, edits[k]);
      trace := trace + [out];
      assert forall j :: 0 <= j <= k ==> trace[j] == oldTrace[j];
      assert trace[k + 1] == out && trace[k] == prev;
      k := k + 1;
    }
  }

  // ---------------------------------------------------------------- whitespace (Python str.isspace / regex \s)
  predicate IsSpace(c: char) {
    c == ' ' || ('\t' <= c <= '\r') || ('\U{001c}' <= c <= '\U{001f}') || c == '\U{0085}' || c == '\U{00A0}'
    || c == '\U{1680}' || ('\U{2000}' <= c <= '\U{200A}') || c == '\U{2028}' || c == '\U{2029}' || c == '\U{202F}'
    || c == '\U{205F}' || c == '\U{3000}'
  }

  // regex \w (approximation of Python's Unicode \w: ASCII alnum/_ plus Latin-1/Latin Extended letters)
  predicate IsWord(c: char) {
    ('a' <= c <= 'z') || ('A' <= c <= 'Z') || ('0' <= c <= '9') || c == '_'
    || ('\U{00C0}' <= c <= '\U{024F}' && c != '\U{00D7}' && c != '\U{00F7}') || c == '\U{00AA}' || c == '\U{00B5}' || c == '\U{00BA}'
  }

  function RStrip(s: string): string
    ensures |RStrip(s)| <= |s| && RStrip(s) == s[..|RStrip(s)|]
    ensures |RStrip(s)| == 0 || !IsSpace(RStrip(s)[|RStrip(s)| - 1])
  {
    if |s| > 0 && IsSpace(s[|s| - 1]) then RStrip(s[..|s| - 1]) else s
  }

  function LStrip(s: string): string
    ensures |LStrip(s)| <= |s| && LStrip(s) == s[|s| - |LStrip(s)|..]
    ensures |LStrip(s)| == 0 || !IsSpace(LStrip(s)[0])
  {
    if |s| > 0 && IsSpace(s[0]) then LStrip(s[1..]) else s
  }

  function Lower(c: char): char {
    if 'A' <= c <= 'Z' then (c as int + 32) as char else c
  }

  predicate KeyAt(s: string, i: nat, kw: string)
    requires i <= |s|
  {
    i + |kw| <= |s| && (forall j :: 0 <= j < |kw| ==> Lower(s[i + j]) == kw[j])
    && (i + |kw| == |s| || !IsWord(s[i + |kw|]))
  }

  predicate AnyKeyAt(s: string, i: nat)
    requires i <= |s|
  {
    KeyAt(s, i, "sincerely") || KeyAt(s, i, "respectfully") || KeyAt(s, i, "thank you") || KeyAt(s, i, "regards")
  }

  // only whitespace between the previous line start (or the start of the text) and position i
  predicate AtLineStart(s: string, i: nat)
    requires i <= |s|
    decreases i
  {
    i == 0 || s[i - 1] == '\n' || (IsSpace(s[i - 1]) && AtLineStart(s, i - 1))
  }

  // Python: the start of the last match of (?im)^\s*(sincerely|respectfully|thank you|regards)\b, else len(body).
  // Because the caller strips whitespace on both sides of the cut, cutting at the keyword is equivalent.
  method CloseAt(s: string) returns (at: nat)
    ensures at <= |s|
    ensures at < |s| ==> AnyKeyAt(s, at) && AtLineStart(s, at)
    ensures forall j :: at < j < |s| ==> !(AnyKeyAt(s, j) && AtLineStart(s, j))
  {
    var i := |s|;
    while i > 0
      invariant 0 <= i <= |s|
      invariant forall j :: i <= j < |s| ==> !(AnyKeyAt(s, j) && AtLineStart(s, j))
    {
      i := i - 1;
      if AnyKeyAt(s, i) && AtLineStart(s, i) {
        return i;
      }
    }
    return |s|;
  }

  method InsertSection(body: string, section: string) returns (out: string)
    ensures LStrip(RStrip(section)) == "" ==> out == body
    ensures LStrip(RStrip(section)) != "" ==> (exists at ::
      0 <= at <= |body| && out == RStrip(body[..at]) + "\n\n" + LStrip(RStrip(section)) + "\n\n" + LStrip(body[at..]))
  {
    var sec := LStrip(RStrip(section));
    if sec == "" {
      return body;
    }
    var at := CloseAt(body);
    out := RStrip(body[..at]) + "\n\n" + sec + "\n\n" + LStrip(body[at..]);
  }

  // ---------------------------------------------------------------- normalisation, proven to delete only whitespace
  predicate WS3(c: char) { c == ' ' || c == '\t' || c == '\n' }

  function Ink(s: string): string  // the non-whitespace content
  {
    if |s| == 0 then "" else (if WS3(s[0]) then "" else [s[0]]) + Ink(s[1..])
  }

  lemma InkConcat(a: string, b: string)
    ensures Ink(a + b) == Ink(a) + Ink(b)
  {
    if |a| == 0 {
      assert a + b == b;
    } else {
      assert (a + b)[1..] == a[1..] + b;
      InkConcat(a[1..], b);
    }
  }

  lemma InkAllWS(s: string)
    requires forall i :: 0 <= i < |s| ==> WS3(s[i])
    ensures Ink(s) == ""
  {
    if |s| > 0 {
      InkAllWS(s[1..]);
    }
  }

  function Newlines(n: nat): string
    ensures |Newlines(n)| == n && forall i :: 0 <= i < n ==> Newlines(n)[i] == '\n'
  {
    if n == 0 then "" else "\n" + Newlines(n - 1)
  }

  function Min2(n: nat): nat { if n < 2 then n else 2 }

  // Python: re.sub(r"\n{3,}", "\n\n", s)
  method CollapseNewlines(s: string) returns (out: string)
    ensures Ink(out) == Ink(s)
  {
    out := "";
    var run: nat := 0;
    var i := 0;
    while i < |s|
      invariant 0 <= i <= |s|
      invariant Ink(out) == Ink(s[..i])
    {
      assert s[..i + 1] == s[..i] + [s[i]];
      InkConcat(s[..i], [s[i]]);
      if s[i] == '\n' {
        run := run + 1;
        if run <= 2 {
          InkConcat(out, "\n");
          out := out + "\n";
        }
      } else {
        run := 0;
        InkConcat(out, [s[i]]);
        out := out + [s[i]];
      }
      i := i + 1;
    }
    assert s[..i] == s;
  }

  // Python: re.sub(r"[ \t]+\n", "\n", s)
  method StripTrailingBlanks(s: string) returns (out: string)
    ensures Ink(out) == Ink(s)
  {
    out := "";
    var pend := "";  // spaces/tabs seen since the last other character
    var i := 0;
    while i < |s|
      invariant 0 <= i <= |s|
      invariant forall j :: 0 <= j < |pend| ==> pend[j] == ' ' || pend[j] == '\t'
      invariant Ink(out + pend) == Ink(s[..i])
    {
      assert s[..i + 1] == s[..i] + [s[i]];
      InkConcat(s[..i], [s[i]]);
      InkConcat(out, pend);
      InkAllWS(pend);
      if s[i] == ' ' || s[i] == '\t' {
        InkConcat(out, pend + [s[i]]);
        InkAllWS(pend + [s[i]]);
        pend := pend + [s[i]];
      } else if s[i] == '\n' {
        InkConcat(out, "\n");
        InkConcat(out + "\n", "");
        out := out + "\n";
        pend := "";
      } else {
        InkConcat(out + pend, [s[i]]);
        InkConcat(out + pend + [s[i]], "");
        out := out + pend + [s[i]];
        pend := "";
      }
      i := i + 1;
    }
    InkConcat(out, pend);
    InkAllWS(pend);
    out := out + pend;
    assert s[..i] == s;
  }

  method Normalize(s: string) returns (out: string)
    ensures Ink(out) == Ink(s)
  {
    var a := CollapseNewlines(s);
    out := StripTrailingBlanks(a);
  }

  // ---------------------------------------------------------------- the drop-in replacement for verify.apply_edits
  method ApplyRepair(body: string, edits: seq<Edit>, section: string, protected: seq<string>, guard: bool)
    returns (out: string, applied: nat, failed: nat, rejected: nat)
    ensures applied + failed + rejected == |edits|
    ensures !guard ==> rejected == 0
  {
    var mid: string;
    ghost var trace: seq<string>;
    mid, applied, failed, rejected, trace := ApplyEdits(body, edits, protected, guard);
    var ins := InsertSection(mid, section);
    out := Normalize(ins);
  }
}
