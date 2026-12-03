import streamlit as st
from google import genai
from google.genai import types

SYSTEM = (
    "Bạn là trợ lý chuyên về công nghệ thông tin: lập trình, debug, Git, database, "
    "web, AI/ML, mạng, lộ trình học và phỏng vấn IT cho sinh viên và fresher. "
    "Trả lời bằng tiếng Việt, ngắn gọn, dễ hiểu, có ví dụ code ngắn khi cần. "
    "Nếu câu hỏi không liên quan đến IT, lịch sự từ chối và mời hỏi về IT."
)

st.set_page_config(page_title="Trợ lý AI về IT", page_icon="💻")
st.title("💻 Trợ lý AI về IT")
st.caption("Hỏi về lập trình, lỗi code, Git, database, lộ trình học IT...")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["content"])


def to_contents(messages):
    return [
        types.Content(
            role="user" if m["role"] == "user" else "model",
            parts=[types.Part(text=m["content"])],
        )
        for m in messages
    ]


def stream_reply(messages):
    for chunk in client.models.generate_content_stream(
        model="genemi-3.5-flash-lite",
        contents=to_contents(messages),
        config=types.GenerateContentConfig(system_instruction=SYSTEM),
    ):
        if chunk.text:
            yield chunk.text


if prompt := st.chat_input("Hỏi một câu về IT..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(stream_reply(st.session_state.messages))
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except Exception as e:
            st.error(f"Lỗi khi gọi API: {e}")
            st.session_state.messages.pop()
