# 🦐 Chatbot SAKU - Budidaya Udang Vaname

Sistem chatbot cerdas dengan PostgreSQL + pgvector untuk budidaya udang vaname.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start PostgreSQL
```bash
make up
# atau
docker-compose up -d
```

### 3. Test Connection
```bash
make test
# atau
python3.11 database.py
```

### 4. Migrate Data
```bash
make migrate
# atau
python3.11 embedding.py
```

### 5. Start Server
```bash
make server
# atau
python3.11 main.py
```

### 6. Open Browser
```
http://localhost:8000
```

## 📊 Services

- **Web Interface**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **pgAdmin**: http://localhost:5050
- **PostgreSQL**: localhost:5432

## 🛠️ Commands
```bash
make up          # Start PostgreSQL
make test        # Test connection
make migrate     # Migrate CSV data
make server      # Start FastAPI
make logs        # View logs
make db-shell    # PostgreSQL CLI
make stats       # Show statistics
make clean       # Reset database
```

## 📁 Project Structure
```
.
├── docker-compose.yml
├── init.sql
├── .env
├── database.py
├── embedding.py
├── main.py
├── templates/
│   └── index.html
├── main_intent_saku/     # Model folder
└── retrieval_csv.csv     # Dataset
```

## 🔧 Configuration

Edit `.env`:
```bash
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=chatbot_saku
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres123

GEMINI_API_KEY=your_key_here

SIMILARITY_THRESHOLD=0.82
```

## 📈 Features

✅ PostgreSQL + pgvector for vector search  
✅ Intent classification with IndoBERT  
✅ Hybrid ranking (Cosine + BM25)  
✅ Gemini AI fallback  
✅ Self-learning capability  
✅ Chat history logging  
✅ Web interface  

## 🐛 Troubleshooting

### PostgreSQL won't start
```bash
docker-compose logs postgres
```

### Connection refused
```bash
docker ps
docker exec -it chatbot_saku_postgres pg_isready
```

### Reset database
```bash
make clean
make up
make migrate
```

## 📝 License

MIT

---

**Made with ❤️ for Chatbot SAKU**
```

---

## ✅ **SELESAI! Semua File Lengkap**

Sekarang struktur lengkap Anda:
```
coba coba saku bismillah/
├── docker-compose.yml          ✅
├── init.sql                    ✅
├── .env                        ✅
├── .gitignore                  ✅
├── Makefile                    ✅
├── requirements.txt            ✅
├── README.md                   ✅
├── database.py                 ✅
├── embedding.py                ✅
├── main.py                     ✅
├── templates/
│   └── index.html              ✅
├── main_intent_saku/           (sudah ada)
└── retrieval_csv.csv           (sudah ada)