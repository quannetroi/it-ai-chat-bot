import ast
import operator
import re
import unicodedata
from datetime import datetime
from zoneinfo import ZoneInfo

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

LANGS = {
    "Python": ".py",
    "JavaScript": ".js",
    "Java": ".java",
    "C++": ".cpp",
    "SQL": ".sql",
    "HTML/CSS": ".html",
}

SAMPLES_QA = [
    "Git merge khác rebase thế nào?",
    "Đổi 255 sang nhị phân và hex",
    "Tính 2**20 bằng bao nhiêu byte-KB-MB?",
    "Câu hỏi phỏng vấn fresher Python",
]
SAMPLES_CODE = [
    "Viết hàm kiểm tra số nguyên tố",
    "Viết chương trình quản lý danh sách việc cần làm",
    "Viết hàm đảo ngược chuỗi và đếm từ",
    "Viết thuật toán sắp xếp nổi bọt có chú thích",
]

st.set_page_config(page_title="Trợ lý AI về IT", page_icon="💻")
client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

# ---------- Công cụ cho Function Calling ----------
TOOL_LOG = []  # ghi lại công cụ nào đã được bot gọi trong lượt này

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(b) > 1000:
            raise ValueError("Số mũ quá lớn")
        return _OPS[type(node.op)](a, b)
    raise ValueError("Biểu thức không hợp lệ")


def calculate(expression: str) -> dict:
    """Tính một biểu thức toán học, ví dụ '2**20' hoặc '(5+3)*4/2'."""
    try:
        result = _eval(ast.parse(expression, mode="eval").body)
        out = {"result": result}
    except Exception as e:
        out = {"error": str(e)}
    TOOL_LOG.append(f"calculate({expression}) → {out}")
    return out


def convert_base(number: str, from_base: int, to_base: int) -> dict:
    """Đổi số giữa các hệ cơ số 2, 8, 10, 16. Ví dụ number='255', from_base=10, to_base=2."""
    try:
        value = int(number, from_base)
        fmt = {2: "b", 8: "o", 10: "d", 16: "x"}[to_base]
        out = {"result": format(value, fmt)}
    except Exception:
        out = {"error": "Chỉ hỗ trợ cơ số 2, 8, 10, 16 và số hợp lệ"}
    TOOL_LOG.append(f"convert_base({number}, {from_base}→{to_base}) → {out}")
    return out


def get_current_time() -> dict:
    """Lấy ngày giờ hiện tại ở Việt Nam."""
    now = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))
    out = {"time": now.strftime("%H:%M:%S %d/%m/%Y")}
    TOOL_LOG.append(f"get_current_time() → {out}")
    return out


TOOLS = [calculate, convert_base, get_current_time]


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


def extract_code(text):
    """Lấy khối code đầu tiên trong câu trả lời (nếu có)."""
    m = re.search(r"```[\w+#-]*\n(.*?)```", text, re.S)
    return m.group(1).strip("\n") if m else None


# ---------- Thanh bên ----------
with st.sidebar:
    st.header("⚙️ Tùy chọn")
    mode = st.radio("Chế độ", ["💬 Hỏi đáp", "⌨️ Viết code"])
    code_mode = mode.startswith("⌨️")
    if code_mode:
        lang = st.selectbox("Ngôn ngữ", list(LANGS.keys()))
    level = st.selectbox("Trình độ của bạn", list(LEVELS.keys()))
    use_tools = st.toggle("Bật công cụ (tính toán, đổi cơ số, giờ)", value=True)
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
st.caption(
    "Mô tả yêu cầu, bot sẽ viết code kèm giải thích và cách chạy."
    if code_mode
    else "Hỏi về lập trình, lỗi code, Git, database, lộ trình học IT..."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for i, m in enumerate(st.session_state.messages):
    st.chat_message(m["role"]).write(m["content"])
    if m["role"] == "assistant":
        if m.get("code"):
            st.download_button(
                "⬇️ Tải file code",
                m["code"],
                file_name="code" + m.get("ext", ".txt"),
                key=f"dl_{i}",
            )
        st.feedback("thumbs", key=f"fb_{i}")

pending = None
if not st.session_state.messages:
    st.write("Thử nhanh:")
    for s in SAMPLES_CODE if code_mode else SAMPLES_QA:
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
    if code_mode:
        system += (
            f" ĐANG Ở CHẾ ĐỘ VIẾT CODE, ngôn ngữ: {lang}. Với mỗi yêu cầu: "
            f"(1) viết code hoàn chỉnh, chạy được, trong MỘT khối ```{lang.lower()} "
            "có chú thích tiếng Việt ngắn; (2) giải thích ngắn gọn cách hoạt động "
            "bằng 3-5 gạch đầu dòng; (3) hướng dẫn cách chạy. Nếu yêu cầu mơ hồ, "
            "chọn giả định hợp lý và nêu rõ. Không viết mã độc hại "
            "(malware, khai thác lỗ hổng, lừa đảo)."
        )
    elif use_tools:
        system += (
            " Khi cần tính toán, đổi hệ cơ số hoặc biết giờ hiện tại, "
            "hãy dùng công cụ thay vì tự đoán."
        )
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
    config = types.GenerateContentConfig(
        system_instruction=system,
        tools=TOOLS if (use_tools and not code_mode) else None,
    )
    for chunk in client.models.generate_content_stream(
        model=MODEL,
        contents=to_contents(messages),
        config=config,
    ):
        if chunk.text:
            yield chunk.text


placeholder = "Mô tả chương trình bạn muốn viết..." if code_mode else "Hỏi một câu về IT..."
prompt = st.chat_input(placeholder) or pending

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)
    system, hits = build_system(prompt)
    TOOL_LOG.clear()

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(stream_reply(st.session_state.messages, system))
            msg = {"role": "assistant", "content": reply}
            code = extract_code(reply) if code_mode else None
            if code:
                msg["code"] = code
                msg["ext"] = LANGS[lang]
                st.download_button(
                    "⬇️ Tải file code", code, file_name="code" + LANGS[lang], key="dl_new"
                )
            st.session_state.messages.append(msg)
            if TOOL_LOG:
                with st.expander("🔧 Công cụ bot đã gọi"):
                    for line in TOOL_LOG:
                        st.code(line)
            if hits:
                with st.expander("📚 Đoạn tài liệu đã dùng"):
                    for n, t in hits:
                        st.markdown(f"**Đoạn {n}**")
                        st.write(t)
        except Exception as e:
            st.error(f"Lỗi khi gọi API: {e}")
            st.session_state.messages.pop()
