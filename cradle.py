"""
GPT JSON I/O 工具模块

用于与 GPT 模型进行结构化 JSON 数据交换。
提供 JSON Schema 的自动生成、输出解析、格式异常自动修复等功能。

主要组件：
    - GptJsonIO: 核心类，封装了 GPT JSON 交互的全流程
    - Schema: 使用 Pydantic 定义的 JSON Schema 示例
    - gjio: 全局 GptJsonIO 实例

工作原理：
    1. generate_input: 根据 Schema 生成系统提示词，告诉 GPT 返回指定格式的 JSON
    2. generate_output: 解析 GPT 的 JSON 响应为 Pydantic 模型
    3. generate_output_auto_repair: 自动检测并修复损坏的 JSON 响应
"""

class GptJsonIO():
    """
    GPT JSON 输入输出处理器

    职责：
        - 根据 Pydantic Schema 生成 GPT 系统提示词
        - 解析 GPT 返回的 JSON 字符串为结构化数据
        - 自动修复格式异常的 JSON 响应

    使用示例：
        schema = Schema  # 定义好的 Pydantic 模型
        gjio = GptJsonIO(schema)
        sys_prompt = gjio.generate_input()
        result = gjio.generate_output(gpt_response)
    """
    def __init__(self, schema):
        """
        初始化 GptJsonIO

        参数：
            schema: Pydantic BaseModel 子类，定义了期望的 JSON 结构
        """
        self.schema = schema
        # 系统提示词模板，指导 GPT 只返回指定格式的 JSON
        self.prompt = "You should only respond in JSON format as described below.\nResponse Format:\n{json_schema}\nEnsure the response can be parsed by Python json.loads."

    def generate_input(self):
        """
        生成 GPT 系统提示词

        根据 schema 生成包含 JSON Schema 定义的系统提示词，
        引导 GPT 模型输出符合预期结构的 JSON 响应。

        返回值：
            格式化后的系统提示词字符串
        """
        from gpt_json import GPTJSON, GPTMessage, GPTMessageRole
        schema, prompt = self.schema, self.prompt
        self.gptjson = GPTJSON[schema]("^_^")

        messages=[
            GPTMessage(
                role=GPTMessageRole.SYSTEM,
                content=prompt,
            ),
        ]

        format_variables = None
        truncation_options = None
        max_response_tokens = None
        messages = self.gptjson.fill_messages(
                messages, format_variables, truncation_options, max_response_tokens
            )
        return messages[0].content

    def generate_output(self, response):
        """
        解析 GPT 的 JSON 响应

        参数：
            response: GPT 返回的 JSON 字符串

        返回值：
            解析后的 Pydantic 模型实例
        """
        _response = {"choices":[{"message":{"content":response}}]}
        extracted_json, fixed_payload = self.gptjson.extract_json(_response, self.gptjson.extract_type)
        return self.gptjson.schema_model(**extracted_json)

    def generate_repair_prompt(self, broken_json):
        """
        生成 JSON 修复提示词

        当 GPT 返回的 JSON 格式异常时，生成修复提示，
        指导 GPT 修正 JSON 格式。

        参数：
            broken_json: 格式异常的 JSON 字符串

        返回值：
            修复提示词字符串（包含错误信息和损坏的 JSON）
        """
        import json
        error = ""
        try:
            json.loads(broken_json)
        except Exception as e:
            error = e.args[0]
        prompt = f"The following json string is broken, error message is \n```\n{error}\n```\nNow repair it: \n\n" + broken_json
        return prompt

    def generate_output_auto_repair(self, response, gpt_gen_fn):
        """
        自动修复并解析 GPT 响应

        参数：
            response: 包含候选 JSON 的字符串
            gpt_gen_fn: GPT 生成函数 gpt_gen_fn(inputs, sys_prompt)

        返回值：
            解析后的 Pydantic 模型实例

        流程：
            1. 尝试正常解析 JSON
            2. 如果失败，尝试修复一次：
               a) 生成修复提示词
               b) 调用 GPT 修复 JSON
               c) 解析修复后的 JSON
            3. 如果修复也失败，抛出 RuntimeError
        """
        """
        response: string containing canidate json
        gpt_gen_fn: gpt_gen_fn(inputs, sys_prompt)
        """
        try:
            result = self.generate_output(response)
        except:
            try:
                # json 格式异常，尝试修复一次
                print('Repairing json：', response)
                repair_prompt = gjio.generate_repair_prompt(broken_json = response)
                result = gjio.generate_output(gpt_gen_fn(repair_prompt, formatting_sys_prompt))
                print('Repaire json success!', result)
            except Exception as e:
                # 没辙了，放弃治疗
                print('Repaire json fail!')
                raise RuntimeError('Cannot repair json.', str(e))
        return result

import void_terminal as vt
from void_terminal.request_llm.bridge_all import predict_no_ui_long_connection
vt.set_conf(key="API_KEY", value="fk195831-IdP9Pb3W6DCMUIbQwVX6MsSiyxwqybyS")
vt.set_conf(key="LLM_MODEL", value="api2d-gpt-3.5-turbo")

from pydantic import BaseModel, Field
class Schema(BaseModel):
    """示例 Schema：定义一个包含修改后回答的 JSON 结构"""
    revised_answer: str = Field(description="the revised answer.")

# 创建全局 GptJsonIO 实例和格式化系统提示词
gjio = GptJsonIO(Schema)
formatting_sys_prompt = gjio.generate_input()

# 以下为示例调用（被注释）
# res = gjio.generate_output('{\n"revised_answer": "两者都可以，宣传可以推动社会进步，而推动社会进步也可以宣传。",\n}')

# 测试自动修复功能：故意传入一个格式异常的 JSON
res = '{\n"revised_answer": "两者都可以，"宣传"可以推动社会进步，而推动社会进步也可以宣传。",\n}'
res = gjio.generate_output_auto_repair(
    res,
    lambda x, p: predict_no_ui_long_connection(inputs=x, llm_kwargs=vt.get_chat_default_kwargs()['llm_kwargs'], history=[], sys_prompt=p)
)
print(res.revised_answer)
