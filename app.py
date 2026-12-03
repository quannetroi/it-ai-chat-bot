import re
import unicodedata

import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"  # nếu báo lỗi 404 model, chỉ cần sửa dòng này

BASE = (
    "Bạn là trợ lý chuyên về công nghệ thông tin: lập trình, debug, Git, database, "
    "web, AI/ML, mạng, lộ trình học và phỏng vấn IT cho sinh viên và fresher. "
    "Trả lời bằng tiếng Việt, ngắn gọn, dễ hiểu, có ví dụ code ngắn khi cần. "
    "Nếu câu hỏi không liên quan đến IT, lịch sự từ chối và mời hỏi về IT."
)

LEVELS = {
    "Người mới": "Người hỏi là người mới. Giải thích từ cơ bản, tránh thuật ngữ khó, dùng ví dụ đời thường.",
    "Đã biết code": "Người hỏi đã biết code. Trả lời súc tích, đi thẳng vào kỹ thuật.",
    "Luyện phỏng vấn": "Người hỏi đang luyện phỏng vấn. Trả lời như câu trả lời mẫu, rồi gợi ý 1 câu hỏi theo sau.",
}

SAMPLES = [
    "Git merge khác rebase thế nào?",
    "API là gì? Cho ví dụ Python",
    "Lộ trình học AI cho fresher?",
    "Câu hỏi phỏng vấn fresher Python",
]

st.set_page_config(page_title="Trợ lý AI về IT", page_icon="💻")
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])


# ---------- RAG mini: tách đoạn + tìm đoạn liên quan ----------
def norm(s):
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s.replace("đ", "d")


def tokens(s):
    return {w for w in re.split(r"[^a-z0-9]+", norm(s)) if len(w) > 1}


def chunk_text(text, size=700):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) < size:
            cur = f"{cur}\n\n{p}" if cur else p
        else:
            if cur:
                chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


def retrieve(question, chunks, k=3):
    qt = tokens(question)
    scored = [(len(qt & tokens(c)), i) for i, c in enumerate(chunks)]
    scored = sorted([s for s in scored if s[0] > 0], reverse=True)[:k]
    return [(i + 1, chunks[i]) for _, i in scored]


# ---------- Thanh bên ----------
with st.sidebar:
    st.header("⚙️ Tùy chọn")
    level = st.selectbox("Trình độ của bạn", list(LEVELS.keys()))
    uploaded = st.file_uploader("Tài liệu riêng (.txt, .md)", type=["txt", "md"])
    if st.button("🗑️ Xóa hội thoại"):
        st.session_state.messages = []
        st.rerun()

chunks = []
if uploaded is not None:
    chunks = chunk_text(uploaded.getvalue().decode("utf-8", errors="ignore"))
    st.sidebar.caption(f"Đã tách tài liệu thành {len(chunks)} đoạn")

# ---------- Giao diện ----------
st.title("💻 Trợ lý AI về IT")
st.caption("Hỏi về lập trình, lỗi code, Git, database, lộ trình học IT...")

if "messages" not in st.session_state:
    st.session_state.messages = []

for i, m in enumerate(st.session_state.messages):
    st.chat_message(m["role"]).write(m["content"])
    if m["role"] == "assistant":
        st.feedback("thumbs", key=f"fb_{i}")

pending = None
if not st.session_state.messages:
    st.write("Thử hỏi nhanh:")
    for s in SAMPLES:
        if st.button(s, key=f"sample_{s}"):
            pending = s


def to_contents(messages):
    return [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["content"])],
        )
        for m in messages
    ]


def build_system(question):
    system = BASE + " " + LEVELS[level]
    hits = retrieve(question, chunks) if chunks else []
    if hits:
        ctx = "\n\n".join(f"[Đoạn {n}]\n{t}" for n, t in hits)
        system += (
            "\n\nƯu tiên dùng tài liệu sau để trả lời và ghi rõ 'Nguồn: đoạn N'. "
            "Nếu tài liệu không có thông tin, hãy nói rõ rồi trả lời bằng kiến thức chung.\n\n"
            + ctx
        )
    return system, hits


def stream_reply(messages, system):
    for chunk in client.models.generate_content_stream(
        model=MODEL,
        contents=to_contents(messages),
        config=types.GenerateContentConfig(system_instruction=system),
    ):
        if chunk.text:
            yield chunk.text


prompt = st.chat_input("Hỏi một câu về IT...") or pending

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)
    system, hits = build_system(prompt)

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(stream_reply(st.session_state.messages, system))
            st.session_state.messages.append({"role": "assistant", "content": reply})
            if hits:
                with st.expander("📚 Đoạn tài liệu đã dùng"):
                    for n, t in hits:
                        st.markdown(f"**Đoạn {n}**")
                        st.write(t)
        except Exception as e:
            st.error(f"Lỗi khi gọi API: {e}")
            st.session_state.messages.pop()
