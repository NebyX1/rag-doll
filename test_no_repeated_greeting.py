"""Comprueba continuidad conversacional durante cuatro turnos."""

from giana.ai_client_config import generate_answer
from giana.conversation import build_chat_messages

SYSTEM = (
    "Sos GIANA. La conversación es continua. Respondé en una frase breve y "
    "no saludes salvo que el usuario te salude en ese turno."
)
questions = [
    "Quiero conocer Lavalleja.",
    "Voy con mi familia.",
    "Preferimos lugares con agua.",
    "¿Cuál elegirías para niños?",
]
history: list[dict[str, str]] = []
answers: list[str] = []

for question in questions:
    answer = generate_answer(build_chat_messages(SYSTEM, history, question))
    answers.append(answer)
    history.extend([
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ])

greetings = sum(answer.lower().lstrip("¡¿ ").startswith("hola") for answer in answers)
print(f"turns={len(answers)}")
print(f"repeated_greetings={greetings}")
print(f"no_repeated_greeting={'PASS' if greetings <= 1 else 'FAIL'}")
for index, answer in enumerate(answers, start=1):
    print(f"turn_{index}={answer}")
