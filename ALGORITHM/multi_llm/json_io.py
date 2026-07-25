# -*- coding: utf-8 -*-
"""
json_io.py - JSON 结构化 IO 工具

提供基于 JSON Schema 的结构化输入输出接口，用于 LLM 的标准化数据交换。

核心功能:
    1. 根据 Pydantic Schema 自动生成 GPT 系统提示词（告诉 GPT 返回何种 JSON 格式）
    2. 从 GPT 的响应中提取并验证 JSON 格式
    3. 自动修复损坏的 JSON（broken JSON repair）

用途:
    在 multi_llm 框架中，此工具用于规范化 LLM 输出，让 GPT-3.5/4 等模型
    返回结构化的 JSON 数据，便于后续的程序化处理。
"""

from pydantic import BaseModel, Field
from typing import List, Optional


class GptJsonIO():
    """
    GPT JSON 结构化输入输出处理器。

    通过定义 Pydantic Schema 来约束 GPT 的输出格式，确保返回可解析的 JSON。

    使用示例:
        from pydantic import BaseModel, Field

        class Schema(BaseModel):
            answer: str = Field(description="The answer to the question.")
        
        gjio = GptJsonIO(Schema)
        sys_prompt = gjio.generate_input()          # 生成系统提示词
        result = gjio.generate_output(gpt_response)  # 解析 GPT 响应
        print(result.answer)                         # 使用 Pydantic 对象属性
    """

    def __init__(self, schema):
        """
        初始化 GptJsonIO。

        参数:
            schema (BaseModel): Pydantic 数据模型，定义 GPT 输出应遵循的 JSON Schema

        工作流程:
            1. 保存 schema（如 class Schema(BaseModel): answer: str）
            2. 构造系统提示词模板，其中 {json_schema} 会被替换为实际的 schema 描述
        """
        self.schema = schema

        # 系统级提示词：告诉 GPT 必须以 JSON 格式回复，且要能被 json.loads 解析
        self.prompt = (
            "You should only respond in JSON format as described below.\n"
            "Response Format:\n{json_schema}\n"
            "Ensure the response can be parsed by Python json.loads."
        )

    def generate_input(self):
        """
        生成系统提示词（SYSTEM role 消息）。

        使用 gpt-json 库将 Pydantic Schema 转换为对 GPT 的格式约束消息。

        工作流程:
            1. 实例化 GPTJSON（gpt-json 库的核心类），传入 schema
            2. 创建 SYSTEM role 的 GPTMessage，内容为格式约束的提示词模板
            3. 调用 fill_messages 填充格式变量（{json_schema} 替换为 schema 描述）
            4. 返回格式化后的系统提示词内容

        返回值:
            str: 格式化后的系统提示词，包含 JSON Schema 约束说明
        """
        from gpt_json import GPTJSON, GPTMessage, GPTMessageRole

        # 步骤1: 使用 schema 实例化 GPTJSON
        schema, prompt = self.schema, self.prompt
        self.gptjson = GPTJSON[schema]("^_^")

        # 步骤2: 创建系统消息
        messages = [
            GPTMessage(
                role=GPTMessageRole.SYSTEM,
                content=prompt,
            ),
        ]

        # 步骤3: 填充格式变量
        format_variables = None
        truncation_options = None
        max_response_tokens = None
        messages = self.gptjson.fill_messages(
            messages, format_variables, truncation_options, max_response_tokens
        )

        # 步骤4: 返回系统提示词内容
        return messages[0].content

    def generate_output(self, response):
        """
        从 GPT 的文本响应中提取 JSON 并验证。

        工作流程:
            1. 将响应包装为 OpenAI API 格式（{'choices': [{'message': {'content': ...}}]})
            2. 调用 GPTJSON.extract_json 提取并验证 JSON
            3. 返回 Pydantic model 实例（可通过属性访问各字段）

        参数:
            response (str): GPT 返回的文本字符串（应为 JSON 格式）

        返回值:
            BaseModel: Pydantic 模型实例，属性与 schema 定义一致
        """
        # 步骤1: 包装为 OpenAI API 格式
        _response = {"choices": [{"message": {"content": response}}]}

        # 步骤2: 提取 JSON（GPTJSON 自动处理格式校验）
        extracted_json, fixed_payload = self.gptjson.extract_json(
            _response, self.gptjson.extract_type
        )

        # 步骤3: 返回 Pydantic model 实例
        return self.gptjson.schema_model(**extracted_json)

    def generate_repair_prompt(self, broken_json):
        """
        生成 JSON 修复提示词。

        当 GPT 返回的 JSON 格式损坏时，根据错误信息生成修复提示词，
        让 GPT 自行修复。

        参数:
            broken_json (str): 损坏的 JSON 字符串

        返回值:
            str: 修复提示词，包含错误信息 + 损坏的 JSON
        """
        import json

        # 步骤1: 尝试解析 JSON，捕获异常
        error = ""
        try:
            json.loads(broken_json)
        except Exception as e:
            error = e.args[0]

        # 步骤2: 构造修复提示词（告诉 GPT 错误原因和需要修复的内容）
        prompt = (
            f"The following json string is broken, error message is \n"
            f"```\n{error}\n```\n"
            f"Now repair it: \n\n" + broken_json
        )
        return prompt

    def generate_output_auto_repair(self, response, gpt_gen_fn):
        """
        从 GPT 响应中提取 JSON，并自动修复损坏的 JSON。

        容错机制:
            1. 先尝试直接解析 JSON
            2. 如果失败，构造修复提示词调用 GPT 重新生成
            3. 如果修复也失败，抛出异常

        参数:
            response (str): GPT 返回的候选 JSON 字符串
            gpt_gen_fn (callable): GPT 生成函数，签名 gpt_gen_fn(inputs, sys_prompt)

        返回值:
            BaseModel: 解析成功后的 Pydantic 模型实例
        """
        try:
            # 步骤1: 直接尝试解析
            result = self.generate_output(response)
        except:
            try:
                # 步骤2: JSON 格式异常，尝试修复一次
                print('Repairing json：', response)
                repair_prompt = self.generate_repair_prompt(broken_json=response)

                # 调用 GPT 修复损坏的 JSON
                result = self.generate_output(
                    gpt_gen_fn(repair_prompt, self.generate_input())
                )
                print('Repaire json success!', result)
            except Exception as e:
                # 步骤3: 修复失败，放弃
                print('Repaire json fail!')
                raise RuntimeError('Cannot repair json.', str(e))

        return result
