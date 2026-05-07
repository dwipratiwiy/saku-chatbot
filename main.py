"""
main.py - FastAPI server untuk Chatbot SAKU
Multi-Label Intent Classification + Hybrid Retrieval
"""
import os
import json
import logging
import re
import requests
import bcrypt
import time
import numpy as np
import torch
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, Optional, List, Tuple
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Form, Query
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from database import (
    load_data_from_postgres, 
    insert_new_knowledge, 
    log_chat_history,
    get_chat_history_by_session, 
    create_session, 
    get_user_sessions,
    rename_session_db, 
    delete_session_db, 
    register_user_db, 
    login_user_db,
    search_sessions_db, 
    check_guest_limit, 
    increment_guest_usage, 
    reset_guest_usage
)
load_dotenv()
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 0.84))
DEVICE = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH_INTENT = os.getenv("MODEL_PATH_INTENT", "main_intent_saku")
MODEL_PATH_SBERT = os.getenv("MODEL_PATH_SBERT", "indobenchmark/indobert-base-p1")
UNKNOWN_INTENT_LABEL = "UNKNOWN_INTENT"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="self_learning")
app = FastAPI(title="Chatbot SAKU", version="4.6.0")
app.add_middleware(
    CORSMiddleware, 
    allow_origins=["*"], 
    allow_credentials=True, 
    allow_methods=["*"], 
    allow_headers=["*"]
)
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")
if os.path.exists("templates"):
    templates = Jinja2Templates(directory="templates")
tokenizer_intent = None
intent_model = None
sbert_model = None
EMB = None
META = None
bm25_model = None
def get_firebase_config_json():
    return json.dumps({
        "apiKey": os.getenv("FIREBASE_API_KEY", "dummy"), 
        "authDomain": os.getenv("FIREBASE_AUTH_DOMAIN", "dummy"), 
        "projectId": os.getenv("FIREBASE_PROJECT_ID", "dummy")
    })
def preprocess_text(text: str) -> str:
    """
    Preprocessing pipeline:
    1. Case Removal - lowercase semua teks
    2. Text Cleaning - hapus karakter spesial, angka berlebih, URL, emoji
    3. Text Normalization - normalisasi spasi dan karakter berulang
    """
    if not text: 
        return ""
    
    text = text.lower()
    
    text = re.sub(r'http\S+|www\.\S+', '', text)        
    text = re.sub(r'[^\w\s\.\,\?\!]', '', text)         
    text = re.sub(r'[\.]{2,}', '.', text)                
    text = re.sub(r'[!]{2,}', '!', text)                 
    text = re.sub(r'[?]{2,}', '?', text)                 
    
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text
def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded: 
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
def generate_session_title(text: str, max_words: int = 3) -> str:
    if not text: 
        return "Chat Baru"
    
    clean_text = re.sub(r'[^\w\s]', '', text.strip())
    words = clean_text.split()
    
    if len(words) <= max_words: 
        return ' '.join(words).capitalize()
    return (' '.join(words[:max_words]) + '...').capitalize()
# ============================================================
# AI & SEARCH LOGIC
# ============================================================
def generate_embedding(text: str, intent: str = None) -> np.ndarray:
    if sbert_model is None: 
        raise RuntimeError("Model SBERT belum dimuat")
    
    input_text = f"[{intent}] {text}" if intent else text
    return sbert_model.encode(
        input_text, 
        convert_to_numpy=True, 
        normalize_embeddings=True, 
        show_progress_bar=False
    )
def classify_intent_multilabel(
    text: str, 
    top_k: int = 2, 
    threshold: float = 0.10
) -> List[Tuple[str, float]]:
    if tokenizer_intent is None:
        return [(UNKNOWN_INTENT_LABEL, 0.0)]
    try:
        inputs = tokenizer_intent(
            text, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=128
        ).to(DEVICE)
        
        with torch.no_grad():
            outputs = intent_model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]
            top_vals, top_ids = torch.topk(probs, min(top_k, len(probs)))
            results = []
            
            for v, i in zip(top_vals, top_ids):
                p = float(v.item())
                label = intent_model.config.id2label.get(
                    int(i.item()), 
                    UNKNOWN_INTENT_LABEL
                )
                results.append((label, p))
                
            if not results:
                results = [(UNKNOWN_INTENT_LABEL, 0.0)]
                
            logger.info(f"Multi-label intents: {[(l, f'{c:.3f}') for l, c in results]}")
            return results
    except Exception as e:
        logger.error(f"Multi-label error: {e}")
        return [(UNKNOWN_INTENT_LABEL, 0.0)]
def retrieve_answer_multilabel(
    candidate_intents: List[str], 
    user_emb: np.ndarray, 
    query_text: str = ""
) -> Dict:
    global bm25_model
    if META is None or META.empty:
        return {
            "answer": "Database kosong", 
            "similarity": 0.0, 
            "matched_intent": "Unknown"
        }     
        
    mask = np.isin(META["Intent"].values, candidate_intents)
    if not mask.any():
        return {
            "answer": "Intent tidak ditemukan", 
            "similarity": 0.0, 
            "matched_intent": "Unknown"
        }
        
    df_filt = META[mask].reset_index(drop=True)
    emb_filt = EMB[mask] 
    logger.info(f"Searching {len(df_filt)} docs across intents: {candidate_intents}")
    cos_scores = cosine_similarity(user_emb.reshape(1, -1), emb_filt)[0]
    
    if bm25_model and query_text:
        tq = query_text.lower().split()
        bs = bm25_model.get_scores(tq)
        bm = bs.max()
        bm25_scores = (bs / bm if bm > 0 else np.zeros_like(bs))[mask]
    else:
        bm25_scores = np.zeros_like(cos_scores)   
             
    hybrid = (0.9 * cos_scores) + (0.1 * bm25_scores)
    best = int(np.argmax(hybrid))
    matched = df_filt.iloc[best]["Intent"]
    
    logger.info(
        f"MultiLabel: Cos={cos_scores[best]:.3f}, "
        f"BM25={bm25_scores[best]:.3f}, "
        f"H={hybrid[best]:.3f}, "
        f"Match={matched}"
    ) 
    
    return {
        "answer": df_filt.iloc[best]["Jawaban"], 
        "similarity": float(hybrid[best]), 
        "matched_intent": matched
    }
def save_and_update_memory(knowledge: Dict, embedding: np.ndarray):
    global EMB, META, bm25_model
    try:
        insert_new_knowledge(knowledge, embedding)
        EMB = np.vstack([EMB, embedding.reshape(1, -1)])
        
        new_row = pd.DataFrame([{
            "Intent": knowledge["Intent"], 
            "Pertanyaan": knowledge["Pertanyaan"], 
            "Jawaban": knowledge["Jawaban"]
        }])
        
        META = pd.concat([META, new_row], ignore_index=True)
        bm25_model = BM25Okapi([
            doc.lower().split() for doc in META["Pertanyaan"].values
        ])
        logger.info(f"Memory updated! Total: {len(META)}")
    except Exception as e:
        logger.error(f"Save failed: {e}")
def generate_ai_response(query: str) -> str:
    if GEMINI_API_KEY and GEMINI_API_KEY != "dummy":
        try:
            res = requests.post(
                f"{GEMINI_API_URL}?key={GEMINI_API_KEY}",
                json={"contents": [{"parts": [{"text": query}]}]},
                headers={"Content-Type": "application/json"},
                timeout=15
            )
            if res.status_code == 200:
                data = res.json()
                if data.get("candidates"):
                    logger.info("Response from Gemini")
                    text = data["candidates"][0]["content"]["parts"][0]["text"]
                    return text.strip()
            logger.warning(f"Gemini gagal ({res.status_code}), fallback ke Groq...")
        except Exception as e:
            logger.warning(f"Gemini error: {e}, fallback ke Groq...")
    if GROQ_API_KEY:
        try:
            res = requests.post(
                GROQ_API_URL,
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [{"role": "user", "content": query}],
                    "max_tokens": 512
                },
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json"
                },
                timeout=15
            )
            if res.status_code == 200:
                logger.info("Response from Groq")
                return res.json()["choices"][0]["message"]["content"].strip()
            logger.error(f"Groq Error {res.status_code}: {res.text}")
        except Exception as e:
            logger.error(f"Groq error: {e}")
    return None
# ============================================================
# HTML ROUTES
# ============================================================
@app.get("/", response_class=HTMLResponse)
async def root(): 
    return RedirectResponse(url="/chat")
@app.get("/login", response_class=HTMLResponse)
async def login_page(req: Request): 
    return templates.TemplateResponse(
        "login.html", 
        {"request": req, "__firebase_config": get_firebase_config_json()}
    )
@app.get("/login-telp", response_class=HTMLResponse)
async def login_telp_page(req: Request): 
    return templates.TemplateResponse(
        "logintelp.html", 
        {"request": req, "__firebase_config": get_firebase_config_json()}
    )
@app.get("/register", response_class=HTMLResponse)
async def register_page(req: Request): 
    return templates.TemplateResponse(
        "register.html", 
        {"request": req, "__firebase_config": get_firebase_config_json()}
    )
@app.get("/chat", response_class=HTMLResponse)
async def chat_page(req: Request, session: Optional[str] = None):
    return templates.TemplateResponse(
        "index.html", 
        {"request": req, "__firebase_config": get_firebase_config_json()}
    )
# ============================================================
# API ENDPOINTS
# ============================================================
@app.get("/guest/check-limit")
async def check_guest_limit_api(request: Request):
    return JSONResponse(check_guest_limit(get_client_ip(request), None))
class ChatRequest(BaseModel):
    text: str
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    is_anonymous: bool = False
    user_name: Optional[str] = None
    
@app.post("/chat")
async def chat_endpoint(payload: ChatRequest, request: Request):
    start_time = time.time()
    text = preprocess_text(payload.text)
    
    if not text: 
        raise HTTPException(400, "Pesan kosong")
        
    uid = payload.user_id
    sid = payload.session_id
    new_session = False
    session_title = None
    if payload.is_anonymous or not uid:
        ip = get_client_ip(request)
        limit_check = check_guest_limit(ip, None)
        if not limit_check.get("allowed", True):
            return JSONResponse({
                "best_answer": "Batas pesan gratis habis. Login untuk lanjut.", 
                "error": "limit_reached"
            }, status_code=403)
        increment_guest_usage(ip, None)
    if uid and not sid:
        session_title = generate_session_title(payload.text)
        sid = create_session(uid, session_title)
        new_session = True
    RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "intent")
    logger.info(f"Retrieval Mode: {RETRIEVAL_MODE}")
    if RETRIEVAL_MODE == "direct":
        logger.info("Direct retrieval mode")
        user_emb = generate_embedding(text, intent=None)
        
        if META is None or META.empty:
            answer = "Database kosong"
            similarity = 0.0
            intent = "Unknown"
            source = "error"
        else:
            cos_scores = cosine_similarity(user_emb.reshape(1,-1), EMB)[0]
            if bm25_model and text:
                bs = bm25_model.get_scores(text.lower().split())
                bm = bs.max()
                bn = (bs / bm) if bm > 0 else np.zeros_like(bs)
            else:
                bn = np.zeros_like(cos_scores)
                
            hybrid = (0.8 * cos_scores) + (0.2 * bn)
            best_idx = int(np.argmax(hybrid))
            answer = META.iloc[best_idx]["Jawaban"]
            similarity = float(hybrid[best_idx])
            intent = META.iloc[best_idx]["Intent"]
            source = "direct_retrieval"
            
            if similarity <= SIMILARITY_THRESHOLD:
                g_prompt = f"""Kamu adalah asisten chatbot SAKU.
Pertanyaan: {payload.text}
Berikan jawaban yang:
1. Spesifik untuk budidaya udang vaname
2. Mudah dipahami petambak Indonesia
3. Praktis dan aplikatif
4. Dalam Bahasa Indonesia santai
5. Maksimal 3 paragraf pendek
Jawaban:"""
                g = generate_ai_response(g_prompt)
                
                if g and len(g.strip()) > 10:
                    answer = g
                    source = "gemini"
                    try: 
                        executor.submit(
                            save_and_update_memory, 
                            {
                                "Intent": intent, 
                                "Pertanyaan": text, 
                                "Jawaban": answer, 
                                "source": "gemini_learning"
                            }, 
                            user_emb
                        )
                    except: 
                        pass
    else:
        # ========================================
        # INTENT-BASED: Selalu cari di Top-2 intent
        # ========================================
        logger.info("Intent-based retrieval mode (Always Top-2)")
        top_intents = classify_intent_multilabel(text, top_k=2)
        intent, conf = top_intents[0]
        source = "Retrieval"
        similarity = 0.0
        if intent == UNKNOWN_INTENT_LABEL or conf < 0.80:
            logger.info(f"Intent unknown or low conf ({conf:.2f})")
            answer = ("Maaf, pertanyaan Anda di luar topik "
                    "budidaya udang vaname. Silakan tanyakan seputar kualitas air, "
                    "kesehatan dan nutrisi udang, pakan, atau peralatan tambak.")
            intent = None
            source = "default"
            similarity = None
        else:
    
            intents_to_search = [t[0] for t in top_intents]
            logger.info(
                f"Multi-intent search: {intents_to_search} "
                f"(conf: {' / '.join(f'{t[1]:.2f}' for t in top_intents)})"
            )
            user_emb = generate_embedding(text, intent)
            multi_res = retrieve_answer_multilabel(
                intents_to_search, 
                user_emb, 
                query_text=text
            )
            
            answer = multi_res["answer"]
            similarity = multi_res["similarity"]
            intent = multi_res["matched_intent"]
            source = "Retrieval"
            if similarity >= SIMILARITY_THRESHOLD:
                logger.info(f"High similarity ({similarity:.2f}), using database")
            else:
                logger.info(f"Low similarity ({similarity:.2f}), fallback to Gemini")
                gemini_prompt = f"""Kamu adalah SAKU, asisten ahli udang vaname.
ATURAN MUTLAK: Kamu HANYA boleh menjawab pertanyaan seputar teknis tambak/budidaya (kualitas air, penyakit, pakan, konstruksi, persiapan lahan). Jika pertanyaan BUKAN tentang teknis budidaya (misalnya: resep masakan, olahan makanan, matematika, umum, dll) kamu WAJIB menjawab HANYA dengan satu kata: OUT_OF_DOMAIN.
Kategori Pertanyaan: {intent}
Pertanyaan: {payload.text}
Jika pertanyaan berhubungan dengan udang, berikan jawaban yang:
- Khusus tentang budidaya udang vaname
- Bahasa Indonesia santai seperti berbicara dengan petambak
- Praktis dan bisa langsung diterapkan
- Maksimal 3 paragraf pendek
Jawaban:"""
                gemini_ans = generate_ai_response(gemini_prompt)
                if gemini_ans and "OUT_OF_DOMAIN" in gemini_ans:
                    logger.warning("Gemini mendeteksi pertanyaan Out of Domain")
                    answer = ("Maaf, pertanyaan Anda di luar topik budidaya udang vaname. "
                              "Silakan tanyakan seputar kualitas air, kesehatan dan nutrisi udang, "
                              "pakan, atau peralatan tambak.")
                    intent = None
                    source = "default"
                    similarity = None
                elif (gemini_ans and len(gemini_ans.strip()) > 10 
                    and "tidak dapat terhubung" not in gemini_ans):
                    answer = gemini_ans
                    source = "generated"
                    try:
                        executor.submit(save_and_update_memory, {
                            "Intent": intent, 
                            "Pertanyaan": text,
                            "Jawaban": answer, 
                            "source": "gemini_learning"
                        }, user_emb)
                    except Exception as e:
                        logger.error(f"Failed to save: {e}")
                else:
                    logger.warning("Gemini invalid, using database")
                    source = "retrieval"


    if payload.user_name and answer:
        name = payload.user_name
        answer_lower = answer.lower()
        name_lower = name.lower()

        already_greeted = (
            answer_lower.startswith("halo")
            and name_lower in answer_lower[:len(name) + 10]
        )
        if not already_greeted:
            answer = f"Halo {name}! {answer}"

    response_time = round(time.time() - start_time, 3)
    response_time_ms = int(response_time * 1000)
    
    if sid:
        log_chat_history(
            payload.text, answer, intent, 
            {
                "source": source, 
                "similarity": similarity, 
                "response_time": response_time, 
                "response_time_ms": response_time_ms
            }, 
            uid, sid
        )
        
    return {
        "best_answer": answer, 
        "intent": intent,           # None jika out of domain
        "similarity": similarity,   # None jika out of domain
        "source": source,           # None jika out of domain (handled di frontend)
        "session_id": sid, 
        "new_session": new_session, 
        "session_title": session_title, 
        "response_time": response_time, 
        "response_time_ms": response_time_ms
    }
@app.post("/login-telp")
async def login_api(
    request: Request, 
    phone_number: str = Form(...), 
    password: str = Form(...)
):
    user = login_user_db(phone_number, password)
    if user:
        reset_guest_usage(get_client_ip(request))
        return {
            "success": True, 
            "user": {
                "uid": str(user['id']), 
                "name": user['display_name'], 
                "email": user.get('email'), 
                "phone": user.get('phone_number')
            }
        }
    return JSONResponse(
        {"success": False, "message": "Login gagal"}, 
        status_code=401
    )
@app.post("/register")
async def register_api(
    display_name: str = Form(...), 
    phone_number: str = Form(...), 
    password: str = Form(...)
):
    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    if register_user_db(display_name, phone_number, hashed): 
        return {"success": True}
    return JSONResponse(
        {"success": False, "message": "Gagal daftar"}, 
        status_code=400
    )
@app.get("/sessions/{user_id}")
async def get_user_sessions_api(user_id: str): 
    return {"sessions": get_user_sessions(user_id)}
@app.get("/session/{session_id}/messages")
async def get_messages_api(session_id: str): 
    return {"messages": get_chat_history_by_session(session_id)}
@app.delete("/session/{session_id}")
async def delete_session_api(session_id: str): 
    return {"success": delete_session_db(session_id)}
class RenameModel(BaseModel): 
    title: str
    
@app.patch("/session/{session_id}")
async def rename_session_api(session_id: str, body: RenameModel): 
    return {"success": rename_session_db(session_id, body.title)}
@app.get("/sessions/search")
async def search_api(user_id: str, q: str = ""): 
    return {"sessions": search_sessions_db(user_id, q)}
@app.on_event("startup")
def startup_event():
    global tokenizer_intent, intent_model, sbert_model
    global EMB, META, bm25_model
    try:
        logger.info("Loading Models...")
        META, EMB = load_data_from_postgres()
        
        tokenizer_intent = AutoTokenizer.from_pretrained(MODEL_PATH_INTENT)
        intent_model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_PATH_INTENT
        ).to(DEVICE).eval()
        
        sbert_model = SentenceTransformer(MODEL_PATH_SBERT)
        bm25_model = BM25Okapi([
            doc.lower().split() for doc in META["Pertanyaan"].values
        ])
        
        logger.info(f"BM25 initialized with {len(META)} documents. Server Ready!")
    except Exception as e:
        logger.error(f"Startup Failed: {e}")
        
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)