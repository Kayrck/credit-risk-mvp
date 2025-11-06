"""
Gera um CSV de carteira sintética com colunas numéricas e texto.
Execute: python data/generate_data.py
"""
import numpy as np
import pandas as pd
import random
from faker import Faker

fake = Faker()
np.random.seed(42)
random.seed(42)

N = 1200 
ids = np.arange(1, N+1)

idade = np.random.randint(18, 80, size=N)
renda = np.round(np.random.normal(loc=4000, scale=2500, size=N).clip(300, None), 2)
saldo_medio = np.round(np.random.normal(loc=2000, scale=2000, size=N).clip(-500, None), 2)
qtde_transacoes = np.random.poisson(lam=30, size=N)
ultimos_pagamentos_atrasados = np.random.poisson(lam=0.3, size=N)


obs_templates = [
    "cliente com salário {r} e histórico de {d} atrasos",
    "registro: reclamações frequentes sobre faturas, saldo médio {s}",
    "bom relacionamento, mas último pagamento com atraso",
    "sem histórico de pends; renda {r}; usa cartão com frequência",
    "região: {rgn}; cliente possui {d} registros de atraso"
]
regions = ["Norte", "Nordeste", "Sudeste", "Sul", "Centro-Oeste"]

texto_observacao = []
for i in range(N):
    t = random.choice(obs_templates).format(r=int(renda[i]), d=int(ultimos_pagamentos_atrasados[i]), s=int(saldo_medio[i]), rgn=random.choice(regions))

    if np.random.rand() < 0.05:
        t += " - observacoes: recente mudança de emprego."
    texto_observacao.append(t)

prob = (
    0.02  # base
    + (idade < 25) * 0.03
    + (renda < 2000) * 0.06
    + (saldo_medio < 0) * 0.08
    + (ultimos_pagamentos_atrasados >= 1) * 0.12
    + (qtde_transacoes < 5) * 0.02
)

prob = np.clip(prob + np.random.normal(0, 0.03, size=N), 0, 1)

inadimplente = (np.random.rand(N) < prob).astype(int)

df = pd.DataFrame({
    "cliente_id": ids,
    "idade": idade,
    "renda": renda,
    "saldo_medio": saldo_medio,
    "qtde_transacoes": qtde_transacoes,
    "ultimos_pagamentos_atrasados": ultimos_pagamentos_atrasados,
    "texto_observacao": texto_observacao,
    "inadimplente": inadimplente
})

df.to_csv("data/carteira_sintetica.csv", index=False)
print("Gerado: data/carteira_sintetica.csv com", len(df), "clientes")
