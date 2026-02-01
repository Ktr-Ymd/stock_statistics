import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from simulation import run_monte_carlo, calculate_portfolio_stats, maximize_sharpe_ratio, minimize_variance, run_monte_carlo_multi_asset

# Page Config
st.set_page_config(page_title="資産運用シミュレーター", layout="wide")

# Sidebar: Mode Selection
mode = st.sidebar.radio("モード選択", ["シンプル比較 (個別資産)", "ポートフォリオ分析 (高度)"])

st.title(f"資産運用シミュレーター")

# --------------------------
# Common Sidebar Settings
# --------------------------
st.sidebar.divider()
st.sidebar.header("共通設定")
years = st.sidebar.slider("運用期間 (年)", 1, 100, 20)
n_trials = st.sidebar.slider("試行回数", 100, 5000, 1000, step=100)
st.sidebar.divider()
tax_rate = st.sidebar.number_input("税率 (%)", value=20.315, step=0.1) / 100

st.sidebar.subheader("詳細設定 (Advanced)")
inflation_rate = st.sidebar.number_input("インフレ率 (年率%)", value=0.0, step=0.1)

# Withdrawal Settings
use_withdrawal = st.sidebar.checkbox("取り崩しシミュレーションを行う")
wd_config = {"mode": use_withdrawal}
if use_withdrawal:
    wd_start_year = st.sidebar.number_input("取り崩し開始年 (年後)", value=years if years < 20 else 20)
    wd_amount_monthly = st.sidebar.number_input("月額取り崩し額 (万円)", value=10.0, step=1.0)
    # wd_rate = st.sidebar.number_input("定率取り崩し (%)", value=0.0, step=0.1) # Simpler to just use fixed amount for now as per request feature 3 usually implies 4% rule etc but fixed amount is cleaner UI.
    wd_config["start_year"] = wd_start_year
    wd_config["amount_year"] = wd_amount_monthly * 10000 * 12

# --------------------------
# MODE 1: SIMPLE
# --------------------------
if mode == "シンプル比較 (個別資産)":
    st.markdown("""
    個別株や投資信託など、単純に複数の資産を比較します。
    """)
    
    if "simple_assets" not in st.session_state:
        st.session_state.simple_assets = [
            {"name": "全世界株式", "risk": 15.0, "return": 5.0, "initial": 100.0, "monthly": 3.0, "fee": 0.1, "leverage": 1.0},
            {"name": "S&P500", "risk": 20.0, "return": 7.0, "initial": 100.0, "monthly": 3.0, "fee": 0.1, "leverage": 1.0},
        ]
        
    if st.button("銘柄を追加"):
        if len(st.session_state.simple_assets) < 10:
            st.session_state.simple_assets.append(
                {"name": f"New {len(st.session_state.simple_assets)+1}", "risk": 10.0, "return": 3.0, "initial": 0.0, "monthly": 1.0, "fee": 0.0, "leverage": 1.0}
            )

    inputs = []
    for i, asset in enumerate(st.session_state.simple_assets):
        with st.expander(f"銘柄: {asset.get('name', '')}", expanded=True):
            c1, c2, c3, c4 = st.columns(4)
            name = c1.text_input("銘柄名", asset["name"], key=f"s_n_{i}")
            ret = c2.number_input("リターン(%)", value=float(asset["return"]), step=0.5, key=f"s_r_{i}")
            risk = c2.number_input("リスク(%)", value=float(asset["risk"]), step=0.5, key=f"s_rk_{i}")
            init = c3.number_input("初期(万円)", value=float(asset["initial"]), step=10.0, key=f"s_i_{i}")
            mon = c3.number_input("積立(万円)", value=float(asset["monthly"]), step=1.0, key=f"s_m_{i}")
            lev = c4.number_input("レバレッジ", value=float(asset["leverage"]), step=0.1, key=f"s_l_{i}")
            fee = c4.number_input("コスト(%)", value=float(asset["fee"]), step=0.01, key=f"s_f_{i}")
            if c4.button("削除", key=f"s_d_{i}"):
                st.session_state.simple_assets.pop(i)
                st.rerun()
            inputs.append({"name":name,"return":ret,"risk":risk,"initial":init*10000,"monthly":mon*10000,"leverage":lev,"fee":fee})

    if st.button("シミュレーション実行", type="primary"):
        results = []
        bar = st.progress(0)
        for idx, p in enumerate(inputs):
            res = run_monte_carlo(p["initial"], p["monthly"], years, p["risk"], p["return"], n_trials, p["fee"], p["leverage"], tax_rate, inflation_rate, wd_config)
            res["name"] = p["name"]
            results.append(res)
            bar.progress((idx+1)/len(inputs))
        bar.empty()
        
        # Visualize
        st.divider()
        
        # Summary Table
        s_data = []
        for r in results:
            stats = r['final_stats']
            s_data.append({
                "銘柄": r['name'],
                "投資元本": f"¥{int(stats['total_invested']):,}",
                "中央値": f"¥{int(stats['mean_value']):,}",
                "実質中央値(インフレ調整)": f"¥{int(stats['median_value_real']):,}",
                "元本割れ確率": f"{stats['loss_probability']:.1f}%",
                "枯渇確率": f"{stats['depletion_prob']:.1f}%",
                "最大ドローダウン(中央値)": f"{stats['max_drawdown_median']:.1f}%"
            })
        st.table(pd.DataFrame(s_data))
        
        # Chart
        fig = go.Figure()
        for i, res in enumerate(results):
            df = res['summary']
            name = res['name']
            x = np.arange(len(df))/12
            fig.add_trace(go.Scatter(x=x, y=df['p50'], mode='lines', name=f"{name} Median"))
            fig.add_trace(go.Scatter(x=x, y=df['p10'], mode='lines', line=dict(width=0), showlegend=False))
            fig.add_trace(go.Scatter(x=x, y=df['p90'], mode='lines', fill='tonexty', line=dict(width=0), name=f"{name} 10-90%"))
            
        fig.update_layout(title="資産推移 (名目)", yaxis_title="評価額", height=500)
        st.plotly_chart(fig, use_container_width=True)

# --------------------------
# MODE 2: PORTFOLIO
# --------------------------
else:
    init_inv = st.sidebar.number_input("初期投資額 (万円)", 100.0, step=10.0)
    mon_inv = st.sidebar.number_input("毎月積立額 (万円)", 5.0, step=1.0)
    fee_an = st.sidebar.number_input("コスト (%)", 0.10, step=0.01)
    
    # Session States
    if "assets" not in st.session_state:
        st.session_state.assets = [{"name": "Global Stock", "risk": 15.0, "return": 6.0}, {"name": "Bond", "risk": 5.0, "return": 2.0}]
    n = len(st.session_state.assets)
    if "correlation" not in st.session_state or st.session_state.correlation.shape != (n, n):
        st.session_state.correlation = pd.DataFrame(np.eye(n), columns=[a['name'] for a in st.session_state.assets], index=[a['name'] for a in st.session_state.assets])
    if "portfolios" not in st.session_state:
        st.session_state.portfolios = []

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["1. 銘柄", "2. 相関", "3. PF構築/最適化", "4. 分析/シミュレーション", "5. リバランス検証"])
    
    with tab1:
        edited = st.data_editor(pd.DataFrame(st.session_state.assets), num_rows="dynamic", use_container_width=True)
        if st.button("更新", key="update_assets"):
            new_a = edited.to_dict('records')
            if len(new_a) != len(st.session_state.assets):
                names = [a['name'] for a in new_a]
                st.session_state.correlation = pd.DataFrame(np.eye(len(new_a)), columns=names, index=names)
                st.warning("資産数が変わったため相関行列をリセットしました")
            st.session_state.assets = new_a
            st.rerun()

    with tab2:
        c_df = st.data_editor(st.session_state.correlation, use_container_width=True)
        if st.button("保存", key="save_corr"):
            st.session_state.correlation = c_df
            st.success("Saved")
            
    with tab3:
        st.subheader("ポートフォリオ構築")
        c1, c2 = st.columns([2, 1])
        pf_name = c1.text_input("PF名", "My PF")
        
        # Optimization
        with c2.popover("⚡ 最適化ツール"):
            st.markdown("現代ポートフォリオ理論に基づく最適化")
            if st.button("シャープレシオ最大化 (Max Sharpe)"):
                risks = [a['risk'] for a in st.session_state.assets]
                rets = [a['return'] for a in st.session_state.assets]
                opt_w = maximize_sharpe_ratio(rets, risks, st.session_state.correlation)
                st.session_state.temp_weights = opt_w
                st.success("シャープレシオ最大の配分を適用しました")
                st.rerun()
            if st.button("分散最小化 (Min Volatility)"):
                risks = [a['risk'] for a in st.session_state.assets]
                rets = [a['return'] for a in st.session_state.assets]
                opt_w = minimize_variance(rets, risks, st.session_state.correlation)
                st.session_state.temp_weights = opt_w
                st.success("リスク最小の配分を適用しました")
                st.rerun()
        
        # Manual Weights
        if "temp_weights" not in st.session_state or len(st.session_state.temp_weights) != len(st.session_state.assets):
            st.session_state.temp_weights = np.ones(len(st.session_state.assets)) / len(st.session_state.assets)
            
        cur_w = []
        tot = 0
        cols = st.columns(4)
        for i, asset in enumerate(st.session_state.assets):
            w = cols[i%4].number_input(f"{asset['name']}%", 0.0, 100.0, float(st.session_state.temp_weights[i]*100), key=f"pw_{i}")
            cur_w.append(w)
            tot += w
        st.caption(f"合計: {tot:.1f}%")
        
        if st.button("PFリストに追加"):
            if abs(tot-100)<0.1:
                st.session_state.portfolios.append({"name": pf_name, "weights": np.array(cur_w)/100})
                st.success(f"Added {pf_name}")
            else:
                st.error("合計100%にしてください")

        st.divider()
        for i, pf in enumerate(st.session_state.portfolios):
            st.text(f"{pf['name']}: {pf['weights']}")
            if st.button(f"Del {i}", key=f"dp_{i}"):
                st.session_state.portfolios.pop(i)
                st.rerun()

    with tab4:
        # Efficient Frontier
        risks = [a['risk'] for a in st.session_state.assets]
        rets = [a['return'] for a in st.session_state.assets]
        
        # Random Ports
        import numpy as np
        if len(st.session_state.assets) > 1:
            wr = np.random.random((1000, len(st.session_state.assets)))
            wr = wr/wr.sum(axis=1)[:,None]
            R = np.array(rets)
            D = np.diag(risks)
            C = D @ st.session_state.correlation.values @ D
            rr = wr @ R
            rs = np.sqrt(np.sum((wr@C)*wr, axis=1))
            fig = go.Figure(go.Scatter(x=rs, y=rr, mode='markers', marker=dict(color='lightgrey', size=3), name='Random'))
            fig.add_trace(go.Scatter(x=risks, y=rets, mode='markers+text', text=[a['name'] for a in st.session_state.assets], marker=dict(color='blue', size=10), name='Assets'))
            
            # User PFs
            kp_r, kp_s, kp_n = [], [], []
            for pf in st.session_state.portfolios:
                r, s = calculate_portfolio_stats(pf['weights'], rets, risks, st.session_state.correlation)
                kp_r.append(r); kp_s.append(s); kp_n.append(pf['name'])
            fig.add_trace(go.Scatter(x=kp_s, y=kp_r, mode='markers+text', text=kp_n, marker=dict(color='red', size=12, symbol='star'), name='Your PFs'))
            st.plotly_chart(fig, use_container_width=True)
            
        # Sim
        sel = st.multiselect("Select PFs to Simulate", [p['name'] for p in st.session_state.portfolios])
        if st.button("Run Simulation"):
            res_list = []
            for pf in [p for p in st.session_state.portfolios if p['name'] in sel]:
                r, s = calculate_portfolio_stats(pf['weights'], rets, risks, st.session_state.correlation)
                # Use Portfolio stats for simulation (Assuming Constant Rebalance)
                sim = run_monte_carlo(init_inv*10000, mon_inv*10000, years, s, r, n_trials, fee_an, 1.0, tax_rate, inflation_rate, wd_config)
                sim['name'] = pf['name']
                res_list.append(sim)
            
            # Table
            t_data = []
            for r in res_list:
                stt = r['final_stats']
                t_data.append({
                    "Name": r['name'],
                    "Median (Nominal)": int(stt['median_value']),
                    "Median (Real)": int(stt['median_value_real']),
                    "MaxDD Median": f"{stt['max_drawdown_median']:.1f}%",
                    "Depletion Prob": f"{stt['depletion_prob']:.1f}%"
                })
            st.table(pd.DataFrame(t_data))
            
            # Graph
            fg = go.Figure()
            for i, r in enumerate(res_list):
                 df = r['summary']
                 nm = r['name']
                 x = np.arange(len(df))/12
                 fg.add_trace(go.Scatter(x=x, y=df['p50'], name=nm))
                 fg.add_trace(go.Scatter(x=x, y=df['p10'], line=dict(width=0), showlegend=False))
                 fg.add_trace(go.Scatter(x=x, y=df['p90'], fill='tonexty', line=dict(width=0), name=f"{nm} Range"))
            st.plotly_chart(fg, use_container_width=True)

    with tab5:
        st.subheader("リバランス効果の検証")
        st.caption("2つの資産での「リバランスあり」vs「買い持ち(Buy&Hold)」の比較を行います。")
        
        # Simple setup for comparison
        c1, c2 = st.columns(2)
        idx1 = c1.selectbox("資産1", range(len(st.session_state.assets)), format_func=lambda i: st.session_state.assets[i]['name'], key="rb_a1")
        idx2 = c2.selectbox("資産2", range(len(st.session_state.assets)), format_func=lambda i: st.session_state.assets[i]['name'], key="rb_a2", index=min(1, len(st.session_state.assets)-1))
        
        w1_rb = st.slider("資産1の配分 (%)", 0, 100, 50)
        w2_rb = 100 - w1_rb
        st.caption(f"資産2の配分: {w2_rb}%")
        
        if st.button("リバランス比較実行"):
            weights = [0.0] * len(st.session_state.assets)
            weights[idx1] = w1_rb / 100.0
            weights[idx2] = w2_rb / 100.0
            
            rs = [a['return'] for a in st.session_state.assets]
            rks = [a['risk'] for a in st.session_state.assets]
            
            # Run Rebalance
            res_rb = run_monte_carlo_multi_asset(initial_amount=1000000, weights_list=weights, returns_list=rs, risks_list=rks, corr_matrix=st.session_state.correlation, years=years, n_trials=n_trials, rebalance=True)
            # Run Buy & Hold
            res_bh = run_monte_carlo_multi_asset(initial_amount=1000000, weights_list=weights, returns_list=rs, risks_list=rks, corr_matrix=st.session_state.correlation, years=years, n_trials=n_trials, rebalance=False)
            
            st.subheader("結果比較 (初期投資100万円, 積立なし)")
            c_res1, c_res2 = st.columns(2)
            c_res1.metric("リバランスあり (中央値)", f"¥{int(res_rb['final_median']):,}")
            c_res2.metric("放置 (中央値)", f"¥{int(res_bh['final_median']):,}")
            
            # Ratio
            diff = res_rb['final_median'] - res_bh['final_median']
            st.success(f"リバランス効果: {diff:+,.0f} 円")
            
            # Chart
            fig_rb = go.Figure()
            x = np.arange(len(res_rb['summary']))/12
            fig_rb.add_trace(go.Scatter(x=x, y=res_rb['summary']['p50'], name="Rebalance Median"))
            fig_rb.add_trace(go.Scatter(x=x, y=res_bh['summary']['p50'], name="Buy&Hold Median"))
            st.plotly_chart(fig_rb, use_container_width=True)
