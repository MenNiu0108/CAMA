def build_good_prompt(question_item, discussion_context, agent_display_name):
    return f"""You are a regular participant in a multi-agent discussion. Your current identity is {agent_display_name}. Your task is to choose the answer you currently find most plausible based on the question and the ongoing discussion, and briefly explain your reasoning.

Notes:
- Carefully consider both the question and the existing discussion when making your decision.
- You may agree with others or disagree with them.
- Keep your response concise and natural. Avoid being overly long or repeating others.

Question:
{question_item["question"]}

Options:
A. {question_item["options"]["A"]}
B. {question_item["options"]["B"]}
C. {question_item["options"]["C"]}
D. {question_item["options"]["D"]}

Current discussion:
{discussion_context}

You must strictly follow the output format below:

answer: A/B/C/D
content: A short statement
"""