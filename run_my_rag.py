# run_my_rag.py

import json
from tqdm import tqdm  # 用于显示漂亮的进度条
from retriever import Retriever  # 从 retriever.py 文件中导入 Retriever 类
from generator import Generator  # 从 generator.py 文件中导入 Generator 类

# --- 配置 ---
# SQuAD 数据集文件路径
# 注意：如果老师提供了简化版的数据集，比如 "dev-v1.1-100.json"，请在这里修改文件名
SQUAD_FILE_PATH = "dev-v1.1-528.json"

# 最终预测结果保存路径
PREDICTIONS_FILE_PATH = "predictions.json"


def main():
    """
    主函数，执行完整的RAG流程
    """
    
    # --- 1. 构建知识库 ---
    print("Step 1: Building knowledge base...")
    knowledge_base = []
    # 使用一个集合(set)来存储已经添加过的上下文，以避免重复
    seen_contexts = set()

    # 打开并读取SQuAD数据集文件
    try:
        with open(SQUAD_FILE_PATH, 'r', encoding='utf-8') as f:
            squad_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file {SQUAD_FILE_PATH} was not found.")
        print("Please make sure you have downloaded the dataset and it is in the same directory as this script.")
        return # 提前退出程序

    # 遍历数据集中的每篇文章
    for article in squad_data['data']:
        # 遍历文章中的每个段落
        for paragraph in article['paragraphs']:
            context = paragraph['context']
            # 如果这个段落的上下文没有被添加过
            if context not in seen_contexts:
                knowledge_base.append(context)
                seen_contexts.add(context)

    print(f"Knowledge base built with {len(knowledge_base)} unique contexts.")

    
    # --- 2. 初始化RAG系统 ---
    print("\nStep 2: Initializing RAG system...")

    # 初始化检索器
    # 构造函数中可以指定不同的嵌入模型, 默认为 'all-MiniLM-L6-v2'
    retriever = Retriever(model_name='/gz-fs/rag/models/all-MiniLM-L6-v2/')
    # 让检索器为知识库文档建立索引 (这一步会花费一些时间)
    retriever.build_index(knowledge_base)

    # 初始化生成器 (这一步会下载并加载大语言模型，首次运行时可能需要几分钟甚至更久)
    # 构造函数中可以指定不同的LLM, 如 'Qwen/Qwen2-7B-Instruct', 'meta-llama/Llama-3-8B-Instruct' 等
    generator = Generator(model_name='models/Qwen2-7B-Instruct')

    print("RAG system initialized successfully.")

    
    # --- 3. 遍历问题、执行RAG并生成答案 ---
    print("\nStep 3: Generating answers for all questions...")
    predictions = {}

    # 遍历数据集中的所有问答对
    all_qas = []
    for article in squad_data['data']:
        for paragraph in article['paragraphs']:
            all_qas.extend(paragraph['qas'])

    # 使用 tqdm 创建一个进度条，方便我们查看进度
    for qa in tqdm(all_qas, desc="Generating Answers"):
        question_text = qa['question']
        question_id = qa['id']

        # 第一步：检索 (Retrieval)
        # 使用检索器为当前问题找到最相关的1个上下文段落
        # 你可以尝试修改 top_k 的值 (比如 2 或 3) 来提供更多上下文，但这会增加Prompt长度
        retrieved_contexts = retriever.search(question_text, top_k=1)
        
        # 将所有检索到的上下文拼接成一个字符串
        combined_context = "\n".join(retrieved_contexts)

        # 第二步：生成 (Generation)
        # 使用生成器，基于问题和检索到的上下文生成答案
        answer_text = generator.generate(question=question_text, context=combined_context)
        
        # 记录预测结果
        predictions[question_id] = answer_text

    
    # --- 4. 保存预测结果 ---
    print("\nStep 4: Saving predictions...")
    with open(PREDICTIONS_FILE_PATH, 'w', encoding='utf-8') as f:
        json.dump(predictions, f, indent=4, ensure_ascii=False)

    print(f"\nAll predictions have been saved to {PREDICTIONS_FILE_PATH}")
    print("Process complete! You can now run the evaluation script.")
    print(f"To evaluate, run this command in your terminal:")
    print(f"python evaluate-v1.1.py {SQUAD_FILE_PATH} {PREDICTIONS_FILE_PATH}")


if __name__ == '__main__':
    main()