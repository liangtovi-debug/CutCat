"""Evaluate a tiny numeric expression language into ordinary editable keys."""
from __future__ import annotations
import ast
import math
import operator
from dataclasses import replace
from .clip_motion import (ClipMotionKeyframe, MOTION_FIELDS, MOTION_FIELD_BOUNDS,
                          validate_motion_keyframes)

_BINARY = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul, ast.Div:operator.truediv}
_UNARY = {ast.USub:operator.neg, ast.UAdd:operator.pos}
_MATH = {'sin':math.sin, 'cos':math.cos, 'sqrt':math.sqrt, 'abs':abs, 'min':min, 'max':max}


def parse_formula(source):
    if not isinstance(source, str) or not 0 < len(source) <= 256:
        raise ValueError('Enter up to 256 characters.')
    try:
        tree = ast.parse(source.strip(), mode='eval')
    except (SyntaxError, RecursionError, ValueError):
        raise ValueError('Invalid expression.') from None
    if len(list(ast.walk(tree))) > 64:
        raise ValueError('Expression is too complex.')

    def compute(node, names):
        if isinstance(node, ast.Constant) and type(node.value) in (int,float):
            answer = float(node.value)
        elif isinstance(node, ast.Name) and node.id in names:
            answer = names[node.id]
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            answer = _UNARY[type(node.op)](compute(node.operand,names))
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            answer = _BINARY[type(node.op)](compute(node.left,names),compute(node.right,names))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in _MATH and not node.keywords
              and len(node.args)==(2 if node.func.id in ('min','max') else 1)):
            answer = _MATH[node.func.id](*(compute(arg,names) for arg in node.args))
        else:
            raise ValueError('Unsupported expression. Use numeric operators and the listed functions only.')
        if not math.isfinite(answer) or abs(answer)>1.e12:
            raise ValueError('Expression result is out of range.')
        return answer
    return lambda **values:compute(tree.body, dict(pi=math.pi,**values))


def bake(keys, base, duration, fps, field, source):
    if field not in MOTION_FIELDS or duration < 1 or fps <= 0:
        raise ValueError('Invalid motion range.')
    evaluate = parse_formula(source)
    # Shared position/scale keys cannot be sparsely rewritten without changing
    # the other channels' easing. Preserve their exact keys and mode if present.
    if keys:
        visible = [k for k in keys if 0 <= k.frame < duration]
        if not visible:
            raise ValueError('Add a visible motion key first.')
        samples = keys
    else:
        count = min(duration, 64)
        samples = [ClipMotionKeyframe(round(i*(duration-1)/max(1,count-1)), *base)
                   for i in range(count)]
    result=[]
    for key in samples:
        frame=key.frame
        if frame<0 or frame>=duration:
            result.append(key)
            continue
        value=evaluate(t=float(frame/fps),f=frame,u=frame/max(1,duration-1),v=getattr(key,field))
        lo,hi=MOTION_FIELD_BOUNDS[field]
        if not lo<=value<=hi:
            raise ValueError(f'{field} must be in [{lo}, {hi}]')
        result.append(replace(key, **{field:value}))
    validate_motion_keyframes(result)
    return result
