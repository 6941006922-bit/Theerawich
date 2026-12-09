import json
import os
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# 1. ตั้งค่าหน้าเว็บ (Page Config)
st.set_page_config(
    page_title="VocabLens - NLP Article & Vocabulary Analyzer",
    page_icon="📚",
    layout="wide",
)


# 2. กำหนดโครงสร้าง Output (Structured Output) เพื่อให้แปลงเป็น DataFrame ได้อย่างแม่นยำ
class VocabItem(BaseModel):
    word: str = Field(description="คำศัพท์ภาษาอังกฤษ (ในรูปพื้นฐาน/Lemma)")
    pos: str = Field(
        description="ชนิดของคำ เช่น Noun, Verb, Adjective, Adverb, Idiom"
    )
    cefr_level: str = Field(
        description="ระดับความยากตามมาตรฐาน CEFR (A1, A2, B1, B2, C1, C2)"
    )
    thai_meaning: str = Field(
        description="คำแปลภาษาไทยที่เหมาะสมกับบริบทในบทความ"
    )
    context_from_text: str = Field(
        description="ประโยคหรือวลีที่พบคำนี้ในบทความต้นฉบับ"
    )
    new_example_sentence: str = Field(
        description="ตัวอย่างประโยคใหม่ที่แต่งขึ้นเพื่อช่วยจำ"
    )


class NLPAnalysisResult(BaseModel):
    summary_th: str = Field(
        description="สรุปใจความสำคัญของบทความ เป็นภาษาไทยที่กระชับและเข้าใจง่าย"
    )
    tone_and_domain: str = Field(
        description="น้ำเสียง (Tone) และหมวดหมู่ของบทความ (Domain) เช่น Academic, News, Business"
    )
    vocabularies: list[VocabItem] = Field(
        description="รายการคำศัพท์ที่น่าสนใจจากบทความ เรียงลำดับจากระดับ CEFR ยากสุด (C2) ไปหาง่ายสุด (A1)"
    )


# 3. ส่วนหัวของแอปและข้อมูลผู้พัฒนา (ตามเกณฑ์ Assignment)
st.title("📚 VocabLens: เครื่องมือวิเคราะห์บทความและสกัดคำศัพท์เชิงลึก")
st.markdown(
    "**พัฒนาโดย:** `Theerawich Maneerattanasak` | **Powered by:** Google Gemini API & Streamlit"
)
st.divider()

# 4. ตั้งค่าการเชื่อมต่อ Gemini API จาก Streamlit Secrets
try:
    api_key = st.secrets["GEMINI_API_KEY"]
    client = genai.Client(api_key=api_key)
except Exception:
    st.error(
        "⚠️ ไม่พบ `GEMINI_API_KEY` ใน Streamlit Secrets กรุณาตั้งค่า API Key ก่อนใช้งาน"
    )
    st.stop()


# ฟังก์ชันเรียกใช้งาน Gemini API
def analyze_text_with_gemini(
    text_input: str, target_level: str, num_words: int
) -> NLPAnalysisResult:
    prompt = f"""
    คุณคือผู้เชี่ยวชาญด้านภาษาศาสตร์และ NLP (Natural Language Processing)
    จงวิเคราะห์ข้อความภาษาอังกฤษต่อไปนี้ และดำเนินการตามขั้นตอนอย่างละเอียด:
    1. สรุปใจความสำคัญเป็นภาษาไทยที่สละสลวย เข้าใจง่าย
    2. ระบุน้ำเสียง (Tone) และหมวดหมู่ (Domain) ของข้อความ
    3. คัดเลือกคำศัพท์หรือสำนวนที่น่าสนใจและมีประโยชน์จำนวน {num_words} คำ โดยเน้นคำศัพท์ที่เหมาะสำหรับผู้เรียนระดับ {target_level} ขึ้นไป
    4. ระบุชนิดของคำ (Part of Speech), ระดับความยาก (CEFR Level), คำแปลภาษาไทยตามบริบท, ยกประโยคจากต้นฉบับ และแต่งตัวอย่างประโยคใหม่
    5. เรียงลำดับคำศัพท์ในลิสต์จากระดับความยากมากที่สุด (C2) ไปหาน้อยที่สุด (A1)

    ข้อความที่ต้องการวิเคราะห์:
    \"\"\"{text_input}\"\"\"
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=NLPAnalysisResult,
            temperature=0.3,
        ),
    )
    data = json.loads(response.text)
    return NLPAnalysisResult(**data)


# 5. Sidebar สำหรับปรับแต่งการวิเคราะห์ (Prompt Parameters)
with st.sidebar:
    st.header("⚙️ ตั้งค่าการวิเคราะห์ NLP")
    target_level = st.selectbox(
        "เลือกระดับความยากคำศัพท์ขั้นต่ำ (CEFR):",
        options=[
            "B1 (ระดับกลาง)",
            "B2 (ระดับกลางสูง)",
            "C1 (ระดับสูง)",
            "All Levels (ทุกระดับ)",
        ],
        index=0,
    )
    num_words = st.slider(
        "จำนวนคำศัพท์ที่ต้องการสกัด (คำ):", min_value=5, max_value=25, value=10
    )
    st.info(
        "💡 **เคล็ดลับ:** คุณสามารถพิมพ์ข้อความเอง หรืออัปโหลดไฟล์ CSV/Excel ที่มีคอลัมน์ข้อความเพื่อวิเคราะห์ได้"
    )

# 6. ส่วนรับ Input (รองรับทั้งพิมพ์ข้อความเอง และอัปโหลดไฟล์ CSV/Excel)
tab1, tab2 = st.tabs(
    ["✍️ พิมพ์หรือวางบทความ", "📁 อัปโหลดไฟล์ (CSV / Excel)"]
)

text_to_analyze = ""

with tab1:
    sample_text = (
        "Artificial intelligence is rapidly transforming the landscape of natural language processing. "
        "By leveraging large language models, researchers can synthesize vast amounts of unstructured data, "
        "extract nuanced sentiments, and automate intricate linguistic tasks with unprecedented accuracy. "
        "However, mitigating algorithmic bias and ensuring ethical deployment remain paramount challenges."
    )
    user_text = st.text_area(
        "ใส่บทความภาษาอังกฤษที่ต้องการวิเคราะห์:",
        value=sample_text,
        height=180,
        placeholder="วางบทความข่าว บทความวิชาการ หรือเนื้อเรื่องภาษาอังกฤษที่นี่...",
    )
    if st.button("🚀 เริ่มวิเคราะห์บทความ", type="primary", key="btn_text"):
        text_to_analyze = user_text

with tab2:
    uploaded_file = st.file_uploader(
        "อัปโหลดไฟล์ CSV หรือ Excel (.xlsx) ที่มีข้อมูลข้อความ",
        type=["csv", "xlsx"],
    )
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                df_input = pd.read_csv(uploaded_file)
            else:
                df_input = pd.read_excel(uploaded_file)

            st.write("ตัวอย่างข้อมูลจากไฟล์ที่อัปโหลด:")
            st.dataframe(df_input.head(5), use_container_width=True)

            text_col = st.selectbox(
                "เลือกคอลัมน์ที่เก็บข้อความภาษาอังกฤษ:", df_input.columns
            )
            row_idx = st.number_input(
                "เลือกแถวที่ต้องการวิเคราะห์ (Index):",
                min_value=0,
                max_value=len(df_input) - 1,
                value=0,
            )

            if st.button(
                "🚀 วิเคราะห์ข้อมูลจากไฟล์", type="primary", key="btn_file"
            ):
                text_to_analyze = str(df_input.loc[row_idx, text_col])
                st.info(f"**ข้อความที่เลือก:** {text_to_analyze}")
        except Exception as e:
            st.error(f"เกิดข้อผิดพลาดในการอ่านไฟล์: {e}")

# 7. ประมวลผลและแสดงผลด้วย Pandas DataFrame
if text_to_analyze.strip():
    with st.spinner("🤖 Gemini กำลังวิเคราะห์โครงสร้างภาษาและคัดกรองคำศัพท์..."):
        try:
            result = analyze_text_with_gemini(
                text_to_analyze, target_level, num_words
            )

            st.success("✅ วิเคราะห์เสร็จสมบูรณ์!")

            # แสดงผลส่วนสรุปและหมวดหมู่
            col1, col2 = st.columns([3, 1])
            with col1:
                st.subheader("📝 สรุปใจความสำคัญ (ภาษาไทย)")
                st.write(result.summary_th)
            with col2:
                st.subheader("🏷️ หมวดหมู่และน้ำเสียง")
                st.info(result.tone_and_domain)

            # แปลงรายการคำศัพท์เป็น Pandas DataFrame
            st.subheader(
                "📊 ตารางวิเคราะห์คำศัพท์เชิงลึก (เรียงตามความยาก CEFR)"
            )
            vocab_dicts = [item.model_dump() for item in result.vocabularies]
            df_vocab = pd.DataFrame(vocab_dicts)

            # เปลี่ยนชื่อคอลัมน์ให้อ่านง่ายและสวยงาม
            df_vocab.columns = [
                "คำศัพท์ (Word)",
                "ชนิดของคำ (POS)",
                "ระดับความยาก (CEFR)",
                "คำแปลตามบริบท",
                "ประโยคจากบทความ",
                "ตัวอย่างประโยคใหม่",
            ]

            # แสดงผลตารางด้วย Pandas DataFrame
            st.dataframe(df_vocab, use_container_width=True, hide_index=True)

            # ปุ่มดาวน์โหลดผลลัพธ์เป็นไฟล์ CSV (รองรับภาษาไทยด้วย utf-8-sig)
            csv_data = df_vocab.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="📥 ดาวน์โหลดตารางคำศัพท์ (CSV)",
                data=csv_data,
                file_name="vocablens_analysis_result.csv",
                mime="text/csv",
            )

        except Exception as e:
            st.error(f"เกิดข้อผิดพลาดในการเชื่อมต่อกับ Gemini API: {e}")
