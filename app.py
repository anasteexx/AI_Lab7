import ast
import operator
from pathlib import Path

import streamlit as st
from openai import OpenAI


ROOT = Path(__file__).resolve().parent
RESULTS_FILE = ROOT / "rez.md"
MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """
Ти — навчальний помічник студентки. Відповідай українською.
Використовуй попередні повідомлення діалогу, коли це допомагає зрозуміти запит.
Якщо користувач просить виконати арифметичні обчислення, обов'язково
використай інструмент Calculator. Не вигадуй результат калькулятора.
Пояснюй результати коротко й зрозуміло.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Обчислює арифметичний вираз.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Арифметичний вираз, наприклад 12+18+25.",
                    }
                },
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    }
]

OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


st.set_page_config(
    page_title="Навчальний AI-агент",
    page_icon="🎓",
    layout="centered",
)

st.title("Навчальний AI-агент")
st.write(
    "Агент планує виконання запиту, за потреби використовує калькулятор "
    "і враховує попередні повідомлення."
)


def calculate_node(node):
    """Безпечно обчислює дозволені арифметичні операції."""
    if isinstance(node, ast.Expression):
        return calculate_node(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value

    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left = calculate_node(node.left)
        right = calculate_node(node.right)

        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("Завеликий показник степеня.")

        result = OPERATORS[type(node.op)](left, right)

        if abs(result) > 1_000_000_000_000:
            raise ValueError("Результат перевищує допустиме обмеження.")

        return result

    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
        return UNARY_OPERATORS[type(node.op)](calculate_node(node.operand))

    raise ValueError("Вираз містить недозволену операцію.")


def calculator(expression):
    """Інструмент агента для арифметичних обчислень."""
    tree = ast.parse(expression, mode="eval")
    result = calculate_node(tree)
    return str(result)


def create_plan(history, question):
    """Формує короткий видимий план дій перед відповіддю."""
    recent_messages = history[-6:]
    context = "\n".join(
        f"{item['role']}: {item['content']}" for item in recent_messages
    )

    prompt = (
        "Склади короткий план виконання запиту українською, максимум "
        "3 нумеровані кроки. Не показуй внутрішні міркування. "
        "Якщо запиту потрібен калькулятор, зазнач це в плані.\n\n"
        f"Попередній діалог:\n{context or 'Немає'}\n\n"
        f"Новий запит: {question}"
    )

    response = OpenAI().chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )

    return response.choices[0].message.content.strip()


def run_agent(history, question):
    """Виконує запит, за потреби викликає Calculator."""
    client = OpenAI()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history[-10:])
    messages.append({"role": "user", "content": question})

    tool_results = []

    for _ in range(4):
        response = client.chat.completions.create(
            model=MODEL,
            temperature=0.2,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )

        assistant_message = response.choices[0].message

        if not assistant_message.tool_calls:
            return assistant_message.content or "", tool_results

        messages.append(
            {
                "role": "assistant",
                "content": assistant_message.content,
                "tool_calls": [
                    call.model_dump(exclude_none=True)
                    for call in assistant_message.tool_calls
                ],
            }
        )

        for call in assistant_message.tool_calls:
            if call.function.name != "calculator":
                result = "Невідомий інструмент."
            else:
                try:
                    arguments = __import__("json").loads(call.function.arguments)
                    expression = arguments["expression"]
                    result = calculator(expression)
                    tool_results.append(f"{expression} = {result}")
                except Exception as error:
                    result = f"Помилка обчислення: {error}"
                    tool_results.append(result)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                }
            )

    return "Не вдалося завершити завдання за кілька кроків.", tool_results


def save_interaction(question, plan, answer, tool_results):
    """Зберігає запит, план, використані інструменти й відповідь."""
    if not RESULTS_FILE.exists():
        RESULTS_FILE.write_text(
            "# Результати тестування AI-агента\n\n",
            encoding="utf-8",
        )

    tools_text = ", ".join(tool_results) if tool_results else "Не використовувався"

    with RESULTS_FILE.open("a", encoding="utf-8") as file:
        file.write(f"## Запит\n{question}\n\n")
        file.write(f"## План агента\n{plan}\n\n")
        file.write(f"## Інструмент / результат\n{tools_text}\n\n")
        file.write(f"## Відповідь агента\n{answer}\n\n")
        file.write("---\n\n")


if "history" not in st.session_state:
    st.session_state.history = []

if "last_plan" not in st.session_state:
    st.session_state.last_plan = ""

if "last_tools" not in st.session_state:
    st.session_state.last_tools = []


with st.sidebar:
    st.header("Як перевірити агента")
    st.markdown(
        """
1. Запитай: **Що таке змінна у Python?**
2. Запитай: **Обчисли 125 × 8.**
3. Запитай: **Знайди середнє чисел 12, 18, 25 і 30 та поясни результат.**
4. Напиши: **Я вивчаю Python.** Потім: **Порадь завдання для практики**, а далі: **Зроби його простішим.**
5. Запитай: **Перевір калькулятором, скільки буде 19 × 23.**
        """
    )

    if st.button("Очистити історію"):
        st.session_state.history = []
        st.session_state.last_plan = ""
        st.session_state.last_tools = []
        st.rerun()


for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


question = st.chat_input("Напиши навчальне запитання або завдання")

if question:
    previous_history = st.session_state.history.copy()

    with st.chat_message("user"):
        st.markdown(question)

    try:
        with st.chat_message("assistant"):
            with st.spinner("Агент планує виконання..."):
                plan = create_plan(previous_history, question)

            st.markdown("**План агента:**")
            st.markdown(plan)

            with st.spinner("Виконую завдання..."):
                answer, tool_results = run_agent(previous_history, question)

            if tool_results:
                st.markdown("**Використаний інструмент:**")
                for result in tool_results:
                    st.code(result)

            st.markdown("**Відповідь:**")
            st.markdown(answer)

        st.session_state.history.append(
            {"role": "user", "content": question}
        )
        st.session_state.history.append(
            {"role": "assistant", "content": answer}
        )
        st.session_state.last_plan = plan
        st.session_state.last_tools = tool_results

        save_interaction(question, plan, answer, tool_results)

    except Exception as error:
        st.error(f"Сталася помилка: {error}")


if RESULTS_FILE.exists():
    st.divider()
    st.download_button(
        "Завантажити результати rez.md",
        data=RESULTS_FILE.read_text(encoding="utf-8"),
        file_name="rez.md",
        mime="text/markdown",
    )