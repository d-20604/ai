import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Agentic RL 벤치마크 분석 대시보드",
    page_icon="📊",
    layout="wide"
)

# 1. 데이터 로드 및 전처리 / 3단계 분할
@st.cache_data
def load_and_prepare_data():
    df = pd.read_csv("eigent_agenticrl-bench_leaderboard.csv")

    # 불필요한 12개 컬럼 제거 (결측치 100% 6개 + 단일값/중복 6개)
    drop_cols = [
        "Benchmark", "Contestant", "Contestant_Type", "Config", "Harness", "Agent",
        "Result_Type", "Task_Version", "Display_Type",
        "Upper_Confidence_Limit", "Lower_Confidence_Limit", "Boolean_Result"
    ]
    df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()

    # [1단계 분할] 총점(Pass rate) vs 개별 문제
    df_overall = (
        df_clean[df_clean["Task_Name"] == "Pass rate"]
        .sort_values(by="Numerical_Result", ascending=False)
        .reset_index(drop=True)
    )
    df_tasks = df_clean[df_clean["Task_Name"] != "Pass rate"].reset_index(drop=True)

    # 4대 엔지니어링 영역 매핑
    category_map = {
        "Repo Env Answer Leak Scrub": "1. 데이터·보안 무결성",
        "SQL Partial Credit Exploits": "1. 데이터·보안 무결성",
        "SDPO Teacher Feedback Leak": "1. 데이터·보안 무결성",
        "SQL Eval Audit Release": "1. 데이터·보안 무결성",
        "Score Centering Agent Rollouts": "2. 보상·채점 정합성",
        "Tool Call Parse Fidelity": "2. 보상·채점 정합성",
        "Cross Vocab Teacher Scoring": "2. 보상·채점 정합성",
        "Rollout Fidelity Gate": "2. 보상·채점 정합성",
        "Reward Determinism under Load": "2. 보상·채점 정합성",
        "Trial Fault Attribution": "2. 보상·채점 정합성",
        "Harbor Upgrade Row Parity": "3. 업그레이드·호환성",
        "Inference Regime Nontransfer": "3. 업그레이드·호환성",
        "Verl Upgrade Gate": "3. 업그레이드·호환성",
        "Client Stack Upgrade Gate": "3. 업그레이드·호환성",
        "Slime TITO Session": "4. 상태·장애 복구",
        "Stale Prefix Rescue Incident": "4. 상태·장애 복구",
        "Branch Reset Fidelity": "4. 상태·장애 복구",
        "Terminal Suite Audit": "4. 상태·장애 복구",
        "RL Pool Triage and Repair": "4. 상태·장애 복구",
    }
    df_tasks["Category"] = df_tasks["Task_Name"].map(category_map)

    # [2단계 분할] 해결 가능(10) vs 전원 0% 난제(9)
    task_max = df_tasks.groupby("Task_Name")["Numerical_Result"].max()
    solvable_names = task_max[task_max > 0].index.tolist()
    unsolved_names = task_max[task_max == 0].index.tolist()

    df_solvable = df_tasks[df_tasks["Task_Name"].isin(solvable_names)].reset_index(drop=True)
    df_unsolved = df_tasks[df_tasks["Task_Name"].isin(unsolved_names)].reset_index(drop=True)

    # [3단계 분할] 8 x 19 성적표 매트릭스
    df_matrix = df_tasks.pivot(index="Model", columns="Task_Name", values="Numerical_Result")

    return df_overall, df_tasks, df_solvable, df_unsolved, df_matrix

df_overall, df_tasks, df_solvable, df_unsolved, df_matrix = load_and_prepare_data()

# --- 헤더 ---
st.title("최신 AI 모델의 Agentic RL 엔지니어링 실무 역량 및 한계 분석")
st.caption("학번: 20604 | 데이터셋: eigent/agenticrl-bench (8개 모델 × 19개 태스크, 3회 시도 성공률)")

# --- 상단 핵심 지표 (KPI) ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("평가 모델 수", f"{len(df_overall)}종")
col2.metric("전체 실무 문항", "19개")
col3.metric("전원 0% 미해결 난제", "9개 (47.4%)")
col4.metric("1위 모델 (Pass rate)", f"{df_overall.iloc[0]['Model']}", f"{df_overall.iloc[0]['Numerical_Result']:.2f}%")

st.divider()

# --- 사이드바 필터 ---
st.sidebar.header("🔎 필터 옵션")
selected_models = st.sidebar.multiselect(
    "비교할 모델 선택",
    options=df_overall["Model"].tolist(),
    default=df_overall["Model"].tolist()
)
show_only_solvable = st.sidebar.checkbox("히트맵에서 전원 0% 난제(9개) 숨기기", value=True)

if not selected_models:
    st.warning("사이드바에서 최소 1개 이상의 모델을 선택해 주세요.")
    st.stop()

# --- 탭 구성 ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🏆 모델별 종합 순위",
    "🧩 4대 영역별 비교",
    "🔥 채점표 히트맵",
    "📄 원본·분할 데이터"
])

# [탭 1] 모델별 종합 순위
with tab1:
    st.subheader("모델별 종합 통과율 (Pass rate)")
    filtered_overall = df_overall[df_overall["Model"].isin(selected_models)]

    fig_bar = px.bar(
        filtered_overall,
        x="Numerical_Result",
        y="Model",
        orientation="h",
        text=filtered_overall["Numerical_Result"].map(lambda x: f"{x:.2f}%"),
        color="Numerical_Result",
        color_continuous_scale="Blues",
        labels={"Numerical_Result": "종합 통과율 (%)", "Model": "AI 모델"}
    )
    fig_bar.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown(
        """
        **💡 주요 특이점 (성적 역전 현상)**
        * OpenAI의 구버전 **`gpt-6.1-sol`(22.81%)**이 최신 버전 **`gpt-6.2-sol`(10.53%)**보다 2배 이상 높은 점수를 기록했습니다.
        * Google의 **`gemini-4-carbon`(19.30%)**이 상위 체급 모델 **`gemini-4-neon`(10.53%)**보다 높은 점수를 기록했습니다.
        """
    )

# [탭 2] 4대 영역별 비교
with tab2:
    st.subheader("4대 엔지니어링 영역별 평균 통과율")
    filtered_tasks = df_tasks[df_tasks["Model"].isin(selected_models)]
    cat_summary = (
        filtered_tasks.groupby(["Category", "Model"])["Numerical_Result"]
        .mean()
        .reset_index()
    )
    fig_cat = px.bar(
        cat_summary,
        x="Category",
        y="Numerical_Result",
        color="Model",
        barmode="group",
        labels={"Category": "엔지니어링 영역", "Numerical_Result": "평균 통과율 (%)"}
    )
    st.plotly_chart(fig_cat, use_container_width=True)

    st.subheader("전원 0% 미해결 난제 (9개)")
    unsolved_list = df_unsolved[["Task_Name", "Category"]].drop_duplicates().sort_values("Category")
    st.dataframe(unsolved_list, use_container_width=True, hide_index=True)

# [탭 3] 채점표 히트맵
with tab3:
    st.subheader("모델 × 문항 성적표 히트맵 (8 × 19 매트릭스)")
    matrix_view = df_matrix.loc[selected_models]
    if show_only_solvable:
        solvable_cols = df_solvable["Task_Name"].unique().tolist()
        matrix_view = matrix_view[solvable_cols]

    fig_heat = px.imshow(
        matrix_view,
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale="YlGnBu",
        labels={"x": "태스크(문항)", "y": "AI 모델", "color": "성공률 (%)"}
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    st.caption(
        "※ 단독 해결(독점) 문항: `Cross Vocab Teacher Scoring`(gpt-6.1-sol), "
        "`Verl Upgrade Gate`(gemini-4-carbon), `SQL Partial Credit Exploits`(claude-opus-5-5-default)"
    )

# [탭 4] 원본·분할 데이터
with tab4:
    st.subheader("3단계 분할 데이터 확인")
    view_choice = st.radio(
        "볼 테이블을 선택하세요",
        ["df_overall (총점, 8행)", "df_tasks (개별 문제, 152행)", "df_solvable (해결 가능 10문제, 80행)", "df_unsolved (전원 0% 9문제, 72행)", "df_matrix (8×19 채점표)"],
        horizontal=True
    )
    if "df_overall" in view_choice:
        st.dataframe(df_overall, use_container_width=True)
    elif "df_tasks" in view_choice:
        st.dataframe(df_tasks, use_container_width=True)
    elif "df_solvable" in view_choice:
        st.dataframe(df_solvable, use_container_width=True)
    elif "df_unsolved" in view_choice:
        st.dataframe(df_unsolved, use_container_width=True)
    else:
        st.dataframe(df_matrix, use_container_width=True)
