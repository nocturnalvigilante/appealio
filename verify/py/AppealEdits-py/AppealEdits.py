import sys
from typing import Callable, Any, TypeVar, NamedTuple
from math import floor
from itertools import count

import module_ as module_
import _dafny as _dafny
import System_ as System_

# Module: AppealEdits

class default__:
    def  __init__(self):
        pass

    @staticmethod
    def FindFirst(s, pat):
        idx: int = int(0)
        d_0_i_: int
        d_0_i_ = 0
        while ((d_0_i_) + (len(pat))) <= (len(s)):
            if (_dafny.SeqWithoutIsStrInference((s)[d_0_i_:(d_0_i_) + (len(pat)):])) == (pat):
                idx = d_0_i_
                return idx
            d_0_i_ = (d_0_i_) + (1)
        idx = -1
        return idx
        return idx

    @staticmethod
    def ContainsM(s, pat):
        b: bool = False
        d_0_i_: int
        out0_: int
        out0_ = default__.FindFirst(s, pat)
        d_0_i_ = out0_
        b = (d_0_i_) >= (0)
        return b

    @staticmethod
    def ReplaceFirst(s, e):
        t: _dafny.Seq = _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, ""))
        idx: int = int(0)
        if (len((e).find)) == (0):
            rhs0_ = s
            rhs1_ = -1
            t = rhs0_
            idx = rhs1_
            return t, idx
        out0_: int
        out0_ = default__.FindFirst(s, (e).find)
        idx = out0_
        if (idx) == (-1):
            rhs2_ = s
            rhs3_ = -1
            t = rhs2_
            idx = rhs3_
            return t, idx
        t = ((_dafny.SeqWithoutIsStrInference((s)[:idx:])) + ((e).repl)) + (_dafny.SeqWithoutIsStrInference((s)[(idx) + (len((e).find))::]))
        return t, idx

    @staticmethod
    def Preserved(before, after, protected):
        ok: bool = False
        d_0_k_: int
        d_0_k_ = 0
        while (d_0_k_) < (len(protected)):
            d_1_inB_: bool
            out0_: bool
            out0_ = default__.ContainsM(before, (protected)[d_0_k_])
            d_1_inB_ = out0_
            d_2_inA_: bool
            out1_: bool
            out1_ = default__.ContainsM(after, (protected)[d_0_k_])
            d_2_inA_ = out1_
            if (d_1_inB_) and (not(d_2_inA_)):
                ok = False
                return ok
            d_0_k_ = (d_0_k_) + (1)
        ok = True
        return ok
        return ok

    @staticmethod
    def ApplyEdits(body, edits, protected, guard):
        out: _dafny.Seq = _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, ""))
        applied: int = int(0)
        failed: int = int(0)
        rejected: int = int(0)
        rhs0_ = body
        rhs1_ = 0
        rhs2_ = 0
        rhs3_ = 0
        out = rhs0_
        applied = rhs1_
        failed = rhs2_
        rejected = rhs3_
        d_0_k_: int
        d_0_k_ = 0
        while (d_0_k_) < (len(edits)):
            d_1_t_: _dafny.Seq
            d_2_idx_: int
            out0_: _dafny.Seq
            out1_: int
            out0_, out1_ = default__.ReplaceFirst(out, (edits)[d_0_k_])
            d_1_t_ = out0_
            d_2_idx_ = out1_
            if (d_2_idx_) == (-1):
                failed = (failed) + (1)
            elif True:
                d_3_ok_: bool
                d_3_ok_ = True
                if guard:
                    out2_: bool
                    out2_ = default__.Preserved(out, d_1_t_, protected)
                    d_3_ok_ = out2_
                if d_3_ok_:
                    out = d_1_t_
                    applied = (applied) + (1)
                elif True:
                    rejected = (rejected) + (1)
            d_0_k_ = (d_0_k_) + (1)
        return out, applied, failed, rejected

    @staticmethod
    def IsSpace(c):
        return ((((((((((((c) == (_dafny.CodePoint(' '))) or (((_dafny.CodePoint('\t')) <= (c)) and ((c) <= (_dafny.CodePoint('\r'))))) or (((_dafny.CodePoint('\U0000001c')) <= (c)) and ((c) <= (_dafny.CodePoint('\U0000001f'))))) or ((c) == (_dafny.CodePoint('\U00000085')))) or ((c) == (_dafny.CodePoint('\U000000A0')))) or ((c) == (_dafny.CodePoint('\U00001680')))) or (((_dafny.CodePoint('\U00002000')) <= (c)) and ((c) <= (_dafny.CodePoint('\U0000200A'))))) or ((c) == (_dafny.CodePoint('\U00002028')))) or ((c) == (_dafny.CodePoint('\U00002029')))) or ((c) == (_dafny.CodePoint('\U0000202F')))) or ((c) == (_dafny.CodePoint('\U0000205F')))) or ((c) == (_dafny.CodePoint('\U00003000')))

    @staticmethod
    def IsWord(c):
        return (((((((((_dafny.CodePoint('a')) <= (c)) and ((c) <= (_dafny.CodePoint('z')))) or (((_dafny.CodePoint('A')) <= (c)) and ((c) <= (_dafny.CodePoint('Z'))))) or (((_dafny.CodePoint('0')) <= (c)) and ((c) <= (_dafny.CodePoint('9'))))) or ((c) == (_dafny.CodePoint('_')))) or (((((_dafny.CodePoint('\U000000C0')) <= (c)) and ((c) <= (_dafny.CodePoint('\U0000024F')))) and ((c) != (_dafny.CodePoint('\U000000D7')))) and ((c) != (_dafny.CodePoint('\U000000F7'))))) or ((c) == (_dafny.CodePoint('\U000000AA')))) or ((c) == (_dafny.CodePoint('\U000000B5')))) or ((c) == (_dafny.CodePoint('\U000000BA')))

    @staticmethod
    def RStrip(s):
        while True:
            with _dafny.label():
                if ((len(s)) > (0)) and (default__.IsSpace((s)[(len(s)) - (1)])):
                    in0_ = _dafny.SeqWithoutIsStrInference((s)[:(len(s)) - (1):])
                    s = in0_
                    raise _dafny.TailCall()
                elif True:
                    return s
                break

    @staticmethod
    def LStrip(s):
        while True:
            with _dafny.label():
                if ((len(s)) > (0)) and (default__.IsSpace((s)[0])):
                    in0_ = _dafny.SeqWithoutIsStrInference((s)[1::])
                    s = in0_
                    raise _dafny.TailCall()
                elif True:
                    return s
                break

    @staticmethod
    def Lower(c):
        if ((_dafny.CodePoint('A')) <= (c)) and ((c) <= (_dafny.CodePoint('Z'))):
            return _dafny.CodePoint(chr((ord(c)) + (32)))
        elif True:
            return c

    @staticmethod
    def KeyAt(s, i, kw):
        def lambda0_(forall_var_0_):
            d_0_j_: int = forall_var_0_
            return not (((0) <= (d_0_j_)) and ((d_0_j_) < (len(kw)))) or ((default__.Lower((s)[(i) + (d_0_j_)])) == ((kw)[d_0_j_]))

        return ((((i) + (len(kw))) <= (len(s))) and (_dafny.quantifier(_dafny.IntegerRange(0, len(kw)), True, lambda0_))) and ((((i) + (len(kw))) == (len(s))) or (not(default__.IsWord((s)[(i) + (len(kw))]))))

    @staticmethod
    def AnyKeyAt(s, i):
        return (((default__.KeyAt(s, i, _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, "sincerely")))) or (default__.KeyAt(s, i, _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, "respectfully"))))) or (default__.KeyAt(s, i, _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, "thank you"))))) or (default__.KeyAt(s, i, _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, "regards"))))

    @staticmethod
    def AtLineStart(s, i):
        return (((i) == (0)) or (((s)[(i) - (1)]) == (_dafny.CodePoint('\n')))) or ((default__.IsSpace((s)[(i) - (1)])) and (default__.AtLineStart(s, (i) - (1))))

    @staticmethod
    def CloseAt(s):
        at: int = int(0)
        d_0_i_: int
        d_0_i_ = len(s)
        while (d_0_i_) > (0):
            d_0_i_ = (d_0_i_) - (1)
            if (default__.AnyKeyAt(s, d_0_i_)) and (default__.AtLineStart(s, d_0_i_)):
                at = d_0_i_
                return at
        at = len(s)
        return at
        return at

    @staticmethod
    def InsertSection(body, section):
        out: _dafny.Seq = _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, ""))
        d_0_sec_: _dafny.Seq
        d_0_sec_ = default__.LStrip(default__.RStrip(section))
        if (d_0_sec_) == (_dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, ""))):
            out = body
            return out
        d_1_at_: int
        out0_: int
        out0_ = default__.CloseAt(body)
        d_1_at_ = out0_
        out = ((((default__.RStrip(_dafny.SeqWithoutIsStrInference((body)[:d_1_at_:]))) + (_dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, "\n\n")))) + (d_0_sec_)) + (_dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, "\n\n")))) + (default__.LStrip(_dafny.SeqWithoutIsStrInference((body)[d_1_at_::])))
        return out

    @staticmethod
    def WS3(c):
        return (((c) == (_dafny.CodePoint(' '))) or ((c) == (_dafny.CodePoint('\t')))) or ((c) == (_dafny.CodePoint('\n')))

    @staticmethod
    def Ink(s):
        d_0___accumulator_ = _dafny.SeqWithoutIsStrInference([])
        while True:
            with _dafny.label():
                if (len(s)) == (0):
                    return (d_0___accumulator_) + (_dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, "")))
                elif True:
                    d_0___accumulator_ = (d_0___accumulator_) + ((_dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, "")) if default__.WS3((s)[0]) else _dafny.SeqWithoutIsStrInference([(s)[0]])))
                    in0_ = _dafny.SeqWithoutIsStrInference((s)[1::])
                    s = in0_
                    raise _dafny.TailCall()
                break

    @staticmethod
    def Newlines(n):
        d_0___accumulator_ = _dafny.SeqWithoutIsStrInference([])
        while True:
            with _dafny.label():
                if (n) == (0):
                    return (d_0___accumulator_) + (_dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, "")))
                elif True:
                    d_0___accumulator_ = (d_0___accumulator_) + (_dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, "\n")))
                    in0_ = (n) - (1)
                    n = in0_
                    raise _dafny.TailCall()
                break

    @staticmethod
    def Min2(n):
        if (n) < (2):
            return n
        elif True:
            return 2

    @staticmethod
    def CollapseNewlines(s):
        out: _dafny.Seq = _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, ""))
        out = _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, ""))
        d_0_run_: int
        d_0_run_ = 0
        d_1_i_: int
        d_1_i_ = 0
        while (d_1_i_) < (len(s)):
            if ((s)[d_1_i_]) == (_dafny.CodePoint('\n')):
                d_0_run_ = (d_0_run_) + (1)
                if (d_0_run_) <= (2):
                    out = (out) + (_dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, "\n")))
            elif True:
                d_0_run_ = 0
                out = (out) + (_dafny.SeqWithoutIsStrInference([(s)[d_1_i_]]))
            d_1_i_ = (d_1_i_) + (1)
        return out

    @staticmethod
    def StripTrailingBlanks(s):
        out: _dafny.Seq = _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, ""))
        out = _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, ""))
        d_0_pend_: _dafny.Seq
        d_0_pend_ = _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, ""))
        d_1_i_: int
        d_1_i_ = 0
        while (d_1_i_) < (len(s)):
            if (((s)[d_1_i_]) == (_dafny.CodePoint(' '))) or (((s)[d_1_i_]) == (_dafny.CodePoint('\t'))):
                d_0_pend_ = (d_0_pend_) + (_dafny.SeqWithoutIsStrInference([(s)[d_1_i_]]))
            elif ((s)[d_1_i_]) == (_dafny.CodePoint('\n')):
                out = (out) + (_dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, "\n")))
                d_0_pend_ = _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, ""))
            elif True:
                out = ((out) + (d_0_pend_)) + (_dafny.SeqWithoutIsStrInference([(s)[d_1_i_]]))
                d_0_pend_ = _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, ""))
            d_1_i_ = (d_1_i_) + (1)
        out = (out) + (d_0_pend_)
        return out

    @staticmethod
    def Normalize(s):
        out: _dafny.Seq = _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, ""))
        d_0_a_: _dafny.Seq
        out0_: _dafny.Seq
        out0_ = default__.CollapseNewlines(s)
        d_0_a_ = out0_
        out1_: _dafny.Seq
        out1_ = default__.StripTrailingBlanks(d_0_a_)
        out = out1_
        return out

    @staticmethod
    def ApplyRepair(body, edits, section, protected, guard):
        out: _dafny.Seq = _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, ""))
        applied: int = int(0)
        failed: int = int(0)
        rejected: int = int(0)
        d_0_mid_: _dafny.Seq = _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, ""))
        out0_: _dafny.Seq
        out1_: int
        out2_: int
        out3_: int
        out0_, out1_, out2_, out3_ = default__.ApplyEdits(body, edits, protected, guard)
        d_0_mid_ = out0_
        applied = out1_
        failed = out2_
        rejected = out3_
        d_1_ins_: _dafny.Seq
        out4_: _dafny.Seq
        out4_ = default__.InsertSection(d_0_mid_, section)
        d_1_ins_ = out4_
        out5_: _dafny.Seq
        out5_ = default__.Normalize(d_1_ins_)
        out = out5_
        return out, applied, failed, rejected


class Edit:
    @classmethod
    def default(cls, ):
        return lambda: Edit_Edit(_dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, "")), _dafny.SeqWithoutIsStrInference(map(_dafny.CodePoint, "")))
    def __ne__(self, __o: object) -> bool:
        return not self.__eq__(__o)
    @property
    def is_Edit(self) -> bool:
        return isinstance(self, Edit_Edit)

class Edit_Edit(Edit, NamedTuple('Edit', [('find', Any), ('repl', Any)])):
    def __dafnystr__(self) -> str:
        return f'AppealEdits.Edit.Edit({self.find.VerbatimString(True)}, {self.repl.VerbatimString(True)})'
    def __eq__(self, __o: object) -> bool:
        return isinstance(__o, Edit_Edit) and self.find == __o.find and self.repl == __o.repl
    def __hash__(self) -> int:
        return super().__hash__()

