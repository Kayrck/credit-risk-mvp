# 💳 Credit Risk MVP

MVP de análise de risco de crédito com **Flask + Machine Learning + OpenAI**, desenvolvido para demonstrar análise de inadimplência e explicações automáticas da IA.

---

## 🚀 Funcionalidades

- 📊 **Dashboard interativo** com gráfico de risco por cliente  
- 💡 **Explicação automática da IA (OpenAI)** para cada previsão  
- 🧠 **Modelo de ML treinado com dados sintéticos**  
- 💰 **Formatação automática de valores (R$, %)** e indicadores visuais  
- 🧾 **Filtro por risco alto**

---

## 🧱 Estrutura do Projeto

```
credit-risk-mvp/
├── app/
│   ├── app.py              # Flask principal
│   ├── utils.py            # Funções auxiliares
│   ├── templates/          # HTMLs (Jinja2)
│   └── static/             # CSS, JS e assets
├── data/
│   └── generate_data.py    # Gera base sintética
├── models/
│   ├── train.py            # Treino do modelo
│   └── predict.py          # Predição
└── README.md
```

---

## ⚙️ Instalação e Execução Local

```bash
# 1️⃣ Clonar o repositório
git clone https://github.com/seu-usuario/credit-risk-mvp.git
cd credit-risk-mvp

# 2️⃣ Criar e ativar o ambiente virtual
python -m venv venv
venv\Scripts\activate     # no Windows
# ou
source venv/bin/activate  # no Mac/Linux

# 3️⃣ Instalar dependências
pip install -r requirements.txt

# 4️⃣ Executar a aplicação
python -m app.app
```

Acesse em: 👉 **http://127.0.0.1:5000**

---

## 📈 Exemplo de uso

- Acesse o dashboard inicial com todos os clientes.  
- Clique em **“Só risco alto”** para filtrar inadimplentes potenciais.  
- Clique em **“Ver”** para abrir detalhes e explicação da IA.  

---

## 🧠 Tecnologias

| Categoria | Ferramenta |
|------------|-------------|
| Backend | Flask |
| IA / ML | scikit-learn, OpenAI API |
| Dados | Pandas, NumPy |
| Frontend | HTML5, CSS3, Chart.js |
| Visual | Dashboard responsivo e didático |

---

## 🧪 Melhorias Futuras

- Conexão com base de dados real (PostgreSQL)  
- Treinamento incremental do modelo  
- API REST para integração externa  
- Deploy em Render / Vercel / Railway  

---

## 👩‍💻 Autor

**Kaylanne Nogueira**  
[LinkedIn](https://www.linkedin.com/in/kaylanne-nogueira) • [GitHub](https://github.com/kayrck)
