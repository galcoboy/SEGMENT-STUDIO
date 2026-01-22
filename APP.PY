import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from io import BytesIO
import os

# הגדרת עמוד (חייב להיות השורה הראשונה)
st.set_page_config(
    page_title="Segment Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- פונקציות עזר (Utility Functions) ---

def load_data(uploaded_file):
    """טעינת קובץ CSV וניקוי בסיסי"""
    try:
        df = pd.read_csv(uploaded_file)
        return df
    except Exception as e:
        st.error(f"שגיאה בטעינת הקובץ: {e}")
        return None

def get_llm_description(cluster_data, api_key=None):
    """
    פונקציה זו שולחת את נתוני הקלאסטר ל-LLM לקבלת שם ותיאור.
    אם אין מפתח API, היא מחזירה נתוני דמה (כדי שהקוד לא יקרוס).
    """
    # סיכום סטטיסטי של הקלאסטר
    summary = cluster_data.describe().to_string()
    
    # אם אין מפתח, נחזיר תשובה גנרית (Simulated Mode)
    if not api_key:
        return "קבוצה ללא שם (Demo)", "נדרש מפתח API לקבלת תיאור אמיתי"
    
    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        
        prompt = f"""
        You are a data analyst. Analyze this cluster summary:
        {summary}
        
        Task:
        1. Give a short name (2-4 words) for this group based on the stats.
        2. Write a 1-sentence description.
        
        Return exactly in this format: Name | Description
        """
        
        completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="llama3-8b-8192",
        )
        response = completion.choices[0].message.content
        
        if "|" in response:
            return response.split("|")[0].strip(), response.split("|")[1].strip()
        else:
            return response, "תיאור נוצר אוטומטית"
            
    except Exception as e:
        return "שגיאה ב-LLM", str(e)

# --- ממשק המשתמש (Main UI) ---

# כותרת ראשית מעוצבת
st.markdown("""
    <div style='background-color:#4CAF50;padding:10px;border-radius:10px'>
    <h1 style='color:white;text-align:center;'>📊 Segment Studio</h1>
    <p style='color:white;text-align:center;'>מערכת פילוח אוטומטי מבוססת AI</p>
    </div>
    <br>
""", unsafe_allow_html=True)

# סרגל צד להגדרות
with st.sidebar:
    st.header("⚙️ הגדרות מערכת")
    api_key = st.text_input("Groq API Key (אופציונלי)", type="password", help="נדרש עבור שמות הקבוצות האוטומטיים")
    st.info("אם לא תזין מפתח, המערכת תעבוד במצב דמה.")
    st.markdown("---")
    st.write("נוצר על ידי: [השם שלך]")

# שלב 1: העלאת קובץ [cite: 15]
st.subheader("1️⃣ העלאת נתונים")
uploaded_file = st.file_uploader("גרור קובץ CSV לכאן", type=['csv'])

if uploaded_file:
    df = load_data(uploaded_file)
    if df is not None:
        st.dataframe(df.head(), use_container_width=True)
        
        # סינון עמודות מספריות בלבד עבור האלגוריתם
        df_numeric = df.select_dtypes(include=['number'])
        
        if df_numeric.empty:
            st.error("הקובץ חייב להכיל עמודות מספריות לביצוע חישובים.")
        else:
            st.success(f"הקובץ נטען בהצלחה! זוהו {len(df_numeric.columns)} עמודות מספריות.")

            st.markdown("---")

            # שלב 2: שיטת המרפק (Elbow Method) [cite: 30]
            st.subheader("2️⃣ ניתוח מספר הקבוצות האופטימלי (Elbow Method)")
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.write("בחר טווח לבדיקה:")
                min_k = st.number_input("Min K", 2, 5, 2)
                max_k = st.number_input("Max K", 6, 15, 10)
                run_elbow = st.button("הרץ ניתוח WCSS")
            
            if run_elbow:
                wcss = []
                k_range = range(min_k, max_k + 1)
                
            
                progress_bar = st.progress(0)
                
                for i, k in enumerate(k_range):
                    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                    kmeans.fit(df_numeric)
                    wcss.append(kmeans.inertia_)
                    progress_bar.progress((i + 1) / len(k_range))
                
                with col2:
                    # ציור גרף עם Seaborn
                    fig, ax = plt.subplots(figsize=(8, 4))
                    sns.lineplot(x=k_range, y=wcss, marker='o', ax=ax, color='purple')
                    ax.set_title('Elbow Method Plot')
                    ax.set_xlabel('Number of Clusters (k)')
                    ax.set_ylabel('WCSS')
                    ax.grid(True)
                    st.pyplot(fig) # [cite: 75]

            st.markdown("---")

            # שלב 3: יצירת הקלאסטרים [cite: 99]
            st.subheader("3️⃣ יצירת קלאסטרים ופילוח")
            
            k_selected = st.slider("בחר את מספר הקבוצות (K) הרצוי:", 2, 10, 3)
            
            if st.button("בצע חלוקה לקבוצות"):
                # הרצת K-Means
                model = KMeans(n_clusters=k_selected, random_state=42, n_init=10)
                df['Cluster'] = model.fit_predict(df_numeric)
                
                # שמירה ב-Session State כדי לא לאבד נתונים ברענון
                st.session_state['clustered_df'] = df
                st.session_state['k'] = k_selected
                st.success(f"הנתונים חולקו בהצלחה ל-{k_selected} קבוצות!")

            # שלב 4: ניתוח AI ומתן שמות [cite: 116]
            if 'clustered_df' in st.session_state:
                df_final = st.session_state['clustered_df']
                
                # הצגת התפלגות ראשונית
                st.write("חלוקה ראשונית (לפני AI):")
                initial_stats = df_final['Cluster'].value_counts().reset_index()
                initial_stats.columns = ['Cluster ID', 'Count']
                st.bar_chart(initial_stats.set_index('Cluster ID'))

                st.subheader("4️⃣ פרשנות AI (מתן שמות לקבוצות)")
                
                if st.button("הפעל מודל שפה לניתוח (LLM)"):
                    with st.spinner("ה-AI מנתח את הקבוצות..."):
                        cluster_info = []
                        
                        # לולאה על כל קבוצה
                        for c_id in sorted(df_final['Cluster'].unique()):
                            # סינון הדאטה של הקבוצה הספציפית
                            subset = df_final[df_final['Cluster'] == c_id][df_numeric.columns]
                            
                            # שליחה ל-LLM
                            name, desc = get_llm_description(subset, api_key)
                            
                            cluster_info.append({
                                'Cluster ID': c_id,
                                'Count': len(df_final[df_final['Cluster'] == c_id]),
                                'Name': name,
                                'Description': desc
                            })
                        
                        # יצירת טבלת מיפוי
                        info_df = pd.DataFrame(cluster_info)
                        st.table(info_df) # [cite: 133]
                        
                        # מיזוג השמות לדאטה המקורי
                        id_to_name = dict(zip(info_df['Cluster ID'], info_df['Name']))
                        df_final['Cluster Name'] = df_final['Cluster'].map(id_to_name)
                        st.session_state['final_df'] = df_final

                # שלב 5: ייצוא [cite: 134]
                if 'final_df' in st.session_state:
                    st.markdown("---")
                    st.subheader("5️⃣ ייצוא התוצאות")
                    
                    csv_buffer = BytesIO()
                    st.session_state['final_df'].to_csv(csv_buffer, index=False)
                    
                    st.download_button(
                        label="📥 הורד קובץ CSV מעובד",
                        data=csv_buffer.getvalue(),
                        file_name="segmented_data.csv",
                        mime="text/csv"
                    )
