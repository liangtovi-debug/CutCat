from math import isclose
import pytest
from lumen.motion_formula import bake
from lumen.clip_motion import ClipMotionKeyframe


def test_expression_keeps_hidden_keys_and_editable_interpolation():
    original=[ClipMotionKeyframe(-1),ClipMotionKeyframe(5,4.,interpolation='ease_in'),ClipMotionKeyframe(20)]
    result=bake(original,None,12,30,'x','v+f*2')
    assert result[0]==original[0] and result[-1]==original[-1]
    assert result[1].x==14 and result[1].interpolation=='ease_in' and original[1].x==4
    keys=bake([], (1.,2.,1.,.7), 61, 30,'y','v + sin(2*pi*u)')
    assert len(keys)==61 and isclose(keys[15].y,3.) and isclose(keys[45].y,1.)
    assert all(k.opacity==.7 for k in keys)


@pytest.mark.parametrize('expression',('1/0','sqrt(-1)','t.real','t[0]','unknown(1)','1e500','2**500','[x for x in f]','100000'))
def test_invalid_and_out_of_range_formula_cannot_stage(expression):
    with pytest.raises((ArithmeticError,ValueError)):
        bake([], (0.,0.,1.,1.), 6, 30,'scale',expression)
