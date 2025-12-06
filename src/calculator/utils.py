import ast
import operator
import re

from datasets import load_dataset, DatasetDict


# Define supported operators
operators = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def safe_eval(expr: str) -> float | int:
    """
    Safely evaluate a numerical expression with +, -, *, and / using ast.

    Args:
        expr (str): A string containing the mathematical expression to evaluate.

    Returns:
        float or int: The result of the evaluated expression.

    Raises:
        ValueError: If the expression contains unsupported operations or invalid syntax.
    """
    try:
        expr_ast = ast.parse(expr, mode="eval")  # 把字符串表达式转成一棵语法树
    except SyntaxError as e:
        raise ValueError(f"Invalid expression: {expr}") from e

    def eval_node(node):
        if isinstance(node, ast.Expression):
            return eval_node(node.body)  # 递归解析每个节点

        elif isinstance(node, ast.BinOp):  # 二元操作，如 a + b
            left = eval_node(node.left)
            right = eval_node(node.right)
            op_type = type(node.op)

            if op_type in operators:  # + - * /
                op_func = operators[op_type]
                result = op_func(left, right)
                return result
            else:
                raise ValueError(f"Unsupported operator: {op_type.__name__}")

        elif isinstance(node, ast.UnaryOp):  # 一元操作，如 -a
            operand = eval_node(node.operand)
            if isinstance(node.op, ast.UAdd):
                result = +operand
                print(f"Evaluated unary +{operand} = {result}")
                return result
            elif isinstance(node.op, ast.USub):
                result = -operand
                print(f"Evaluated unary -{operand} = {result}")
                return result
            else:
                raise ValueError(
                    f"Unsupported unary operator: {type(node.op).__name__}"
                )

        # 递归终止条件
        elif isinstance(node, ast.Constant):  # 数字
            if isinstance(node.value, (int, float)):
                return node.value
            else:
                raise ValueError(f"Unsupported constant: {node.value}")

        else:
            raise ValueError(f"Unsupported expression component: {ast.dump(node)}")

    return eval_node(expr_ast.body)


def load_asdiv() -> DatasetDict:
    return load_dataset("/root/autodl-tmp/starter_code/src/calculator/data/asdiv")


def can_use_calculator(s: str) -> bool:
    """Should we invoke the calculator?

    Args:
        s (str): partial generation

    Returns:
        bool: True iff calculator should be used

    Note: Do not worry about if the expression is valid/well-formed.
          We will check that when using the calculator.

    Hint:
        Q1.2
    """
    return s.strip().endswith(">>")


def use_calculator(input: str) -> str:
    """Run calculator on the (potentially not well-formed) string

    If input contains a well-formed expression, concatenate result of the
      expression to input.
    Otherwise, return the input.

    Args:
        s (str): a string, on which calculator should be used

    Returns:
        str

    Hint: safe_eval
    """
    try:
        match = re.search(r"<<([^<>]+)>>", input)
        if not match:
            return input
        expr = match.group(1)
        result = safe_eval(expr)
        return input + str(result)
    except Exception:
        # expression not well formed! fall back to next token prediction
        return input


# def extract_label(answer: str) -> float:
#     try:
#         return float(answer.split(">>")[1])
#     except:
#         return float("nan")

def extract_label(answer: str) -> float:
    """
    从模型输出中提取“最后一个 <<表达式>>数字”，忽略 prompt 本身带的 <<a@b>>c
    """
    matches = re.findall(r"<<([^<>]+)>>\s*(-?\d+(?:\.\d+)?)", answer)

    if not matches:
        return float("nan")  # 没找到就返回 nan

    # matches 例子：[("125-78", "47"), ("20+15", "35")]
    expr, value = matches[-1]  # 最后一个才是模型生成的
    return float(value)
