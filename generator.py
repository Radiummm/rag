# generator.py (最终优化版 - 移除do_sample)

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

class Generator:
    def __init__(self, model_name='Qwen/Qwen2-7B-Instruct'):
        print(f"Loading generator model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        print("Generator model loaded.")

    def generate(self, question: str, context: str) -> str:
        # =================================================================
        # 1. 系统指令 (System Role): 定义模型的身份、核心任务和不可违背的铁律
        # =================================================================
        system_content = """You are a specialized AI model for high-precision extractive question answering.
Your sole purpose is to locate and extract the answer to the user's question directly from the provided text `Context`.

### Rules:
- The answer MUST be a literal substring (a direct quote) from the `Context`.
- Do not rephrase, paraphrase, or explain the answer.
- Do not add any extra information, context, or introductory phrases like "The answer is...".
- Respond ONLY with the extracted answer phrase and nothing else."""

        # =================================================================
        # 2. 用户指令 (User Role): 提供高质量的Few-Shot范例，手把手教会模型
        # =================================================================
        user_content = f"""Follow the rules above precisely. Here are two examples demonstrating the correct output format:

---
### Example 1:
Context: The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889.
Question: Who is the Eiffel Tower named after?
Answer: Gustave Eiffel
---
### Example 2:
Context: The first person to walk on the Moon was Neil Armstrong. The Apollo 11 mission landed on the Moon on July 20, 1969.
Question: When did the Apollo 11 mission land on the Moon?
Answer: July 20, 1969
---

Now, perform the real task based on the examples.

### Real Task:
Context: {context}
Question: {question}
Answer:"""
        
        # 3. 构建 messages 列表
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content}
        ]
        
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        
        # 生成答案 (已移除 do_sample, temperature, top_p 参数)
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=30 # SQuAD答案通常很短，30个token足够
        )
        
        # 解码时跳过prompt部分
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response.strip()