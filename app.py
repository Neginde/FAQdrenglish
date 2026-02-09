import os
import sys
import logging
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import gradio as gr

# تنظیمات logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler()]
)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# ایجاد app
app = FastAPI(title="FAQ API")

# مدل درخواست
class QuestionRequest(BaseModel):
    text: str

# مدل پاسخ  
class AnswerResponse(BaseModel):
    answer: str
    found: bool

# بارگذاری سیستم جستجو
try:
    from search_engine import SimpleFAQSearch
    searcher = SimpleFAQSearch()
    logging.info("✅ سیستم جستجو بارگذاری شد")
except Exception as e:
    logging.error(f"❌ خطا در بارگذاری سیستم جستجو: {e}")
    # سیستم شبیه‌ساز برای تست
    class SimpleFAQSearch:
        def ask(self, text):
            return {
                "answer": f"این یک پاسخ تستی است برای: {text}",
                "found": True,
                "similarity": 0.9
            }
    searcher = SimpleFAQSearch()

# ==================== FastAPI Endpoints ====================

@app.get("/")
def root():
    return {
        "message": "FAQ API + UI",
        "status": "running",
        "endpoints": {
            "api": "POST /api/ask",
            "ui": "GET /ui",
            "health": "GET /api/health"
        }
    }

@app.get("/api/health")
def health():
    return {"status": "healthy"}

@app.post("/api/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    """پرسیدن سوال و دریافت پاسخ"""
    start_time = time.time()
    try:
        result = searcher.ask(request.text)
        response_time = round((time.time() - start_time) * 1000, 2)
        
        logging.info(
            f"question='{request.text}' | "
            f"found={result.get('found')} | "
            f"response_time_ms={response_time}"
        )

        if isinstance(result, dict):
            if result.get("found", False):
                return {
                    "answer": result.get("answer", ""),
                    "found": True
                }
            else:
                return {
                    "answer": result.get("message", "پاسخی پیدا نشد"),
                    "found": False
                }
        elif isinstance(result, str):
            return {
                "answer": result,
                "found": True
            }
        else:
            return {
                "answer": "خطا در پردازش پاسخ",
                "found": False
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"خطا در جستجو: {str(e)}")

# ==================== Gradio UI ====================

def ask_faq_gradio(question):
    """تابع برای Gradio UI"""
    if not question.strip():
        return "Please enter a question."

    try:
        # استفاده از تابع داخلی
        request = QuestionRequest(text=question)
        response = ask_question(request)
        
        if response.found:
            return response.answer
        else:
            return f"No answer found.\n\n{response.answer}"

    except Exception as e:
        return f"Error: {str(e)}"

def clear_all():
    """پاک کردن فرم"""
    return "", ""

# CSS سفارشی
custom_css = """
:root {
    --primary: #4361ee;
    --success: #06d6a0;
    --warning: #ffd166;
    --danger: #ef476f;
}

.gradio-container {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    min-height: 100vh;
    padding: 20px !important;
}

#main-card {
    background: white;
    border-radius: 20px;
    box-shadow: 0 20px 60px rgba(0,0,0,0.3);
    padding: 30px;
    margin: 0 auto;
    max-width: 1000px;
}

.header {
    text-align: center;
    margin-bottom: 30px;
    border-bottom: 3px solid var(--primary);
    padding-bottom: 15px;
}

.header h1 {
    color: var(--primary);
    font-size: 2em;
    font-weight: 700;
}

.question-box textarea, .answer-box textarea {
    border-radius: 12px !important;
    border: 2px solid #e0e0e0 !important;
    font-size: 16px !important;
    padding: 15px !important;
}

.question-box textarea:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px rgba(67, 97, 238, 0.2) !important;
}

.answer-box textarea {
    background: #f8f9fa !important;
}

.label-title {
    font-size: 1.1em !important;
    font-weight: 600 !important;
    color: var(--primary) !important;
    margin-bottom: 10px !important;
}

button {
    background: linear-gradient(to right, var(--primary), #5a67d8) !important;
    color: white !important;
    border-radius: 10px !important;
    padding: 12px 30px !important;
    font-size: 16px !important;
    font-weight: 600 !important;
}
"""

# ساخت Gradio Interface
with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
    
    with gr.Column(elem_id="main-card"):
        # هدر
        with gr.Column(elem_classes="header"):
            gr.Markdown("# Intelligent Assistant")
            gr.Markdown("Ask questions and get intelligent answers")
        
        # محتوای اصلی
        with gr.Row():
            # ستون چپ - سوال
            with gr.Column(scale=1, elem_classes="question-box"):
                gr.Markdown("""
                <div class="label-title">💭 Ask your Question</div>
                """)
                
                question_input = gr.Textbox(
                    label="",
                    placeholder="Type your question here...",
                    lines=6,
                    show_label=False
                )
                
                with gr.Row():
                    submit_btn = gr.Button(" Find Answer", size="lg")
                    clear_btn = gr.Button(" Clear", variant="secondary", size="lg")
            
            # ستون راست - پاسخ
            with gr.Column(scale=1, elem_classes="answer-box"):
                gr.Markdown("""
                <div class="label-title"> Answer</div>
                """)
                
                answer_output = gr.Textbox(
                    label="",
                    lines=10,
                    interactive=False,
                    show_label=False
                )
        
        # فوتر
        with gr.Column(elem_classes="footer"):
            gr.Markdown("---")
            gr.Markdown("**FAQ Assistant** • Demo Version")

    # ===== EVENT HANDLERS =====
    submit_btn.click(
        fn=ask_faq_gradio,
        inputs=question_input,
        outputs=answer_output
    )
    
    question_input.submit(
        fn=ask_faq_gradio,
        inputs=question_input,
        outputs=answer_output
    )
    
    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[question_input, answer_output]
    )

# ==================== MOUNT GRADO TO FASTAPI ====================
# این خط حیاتی است!
app = gr.mount_gradio_app(app, demo, path="/ui")

# ==================== VERCEL ENTRY POINT ====================
if __name__ == "__main__":
    import uvicorn
    print(" Starting FAQ API + UI on http://localhost:8000")
    print(" API Docs: http://localhost:8000/docs")
    print(" UI: http://localhost:8000/ui")
    uvicorn.run(app, host="0.0.0.0", port=8000)