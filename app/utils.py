# app/utils.py
import os
import openai

# configuração da chave (sempre via variável de ambiente)
openai.api_key = os.getenv("OPENAI_API_KEY")

def explain_text_with_openai(texto_observacao, client_explanation):
    """
    Gera uma explicação em linguagem natural com base na observação textual
    e nos sinais técnicos do modelo (probabilidade ou contribuições).
    """
    # caso o modelo envie apenas um número, tratamos isso
    if isinstance(client_explanation, (float, int)):
        explicacao_tecnica = f"O modelo calculou uma probabilidade de inadimplência de {client_explanation:.2f}."
    elif isinstance(client_explanation, dict):
        contribs = client_explanation.get("contribuicoes", {})
        explicacao_tecnica = f"As principais contribuições técnicas foram: {contribs}."
    else:
        explicacao_tecnica = str(client_explanation)

    # se não houver chave OpenAI, apenas retorna texto localmente
    if not openai.api_key:
        return f"[Explicação Local] {explicacao_tecnica} Texto: {texto_observacao[:200]}..."

    try:
        prompt = (
            "Explique de forma simples e amigável por que este cliente pode estar em risco de inadimplência.\n"
            f"Texto do cliente: {texto_observacao}\n"
            f"Base técnica: {explicacao_tecnica}\n"
        )

        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Você é um analista de crédito experiente."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=150,
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        print(f"[Aviso] Falha ao usar OpenAI API: {e}")
        return f"[Explicação Local Fallback] {explicacao_tecnica} Texto: {texto_observacao[:200]}..."
