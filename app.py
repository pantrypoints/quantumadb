import io, os, re, json, math, datetime as dt
import numpy as np, pandas as pd, streamlit as st
import adb_engine as E

st.set_page_config(page_title="Disaster Oracle", page_icon="🔮", layout="wide")
st.title("🔮 Disaster Oracle")
st.caption("News + social-cycle hazard layer feeding the ADB Kyrgyz/Tajik catastrophe-bond benchmark, forecasting 2026-2028. "
           "The cycle layer is a testable hypothesis: every claim below is scored against a null.")

# ------------------------------------------------------------------ data
SEED = pd.DataFrame([  # status 'verify' = entered from the team's brief, NOT yet checked against a source
    (2023, "TJK", "earthquake", "Murghab/Gorno-Badakhshan earthquake (Feb 2023)", "verify", ""),
    # (2023, "TJK", "flood", "Flooding (user-reported 2023-2025)", "verify", ""),
    # (2024, "TJK", "flood", "Flooding (user-reported 2023-2025)", "verify", ""),
    # (2025, "TJK", "flood", "Flooding (user-reported 2023-2025)", "verify", ""),
    # (2023, "KGZ", "flood", "Floods/mudflows (user-reported 2023-2025)", "verify", ""),
    # (2024, "KGZ", "flood", "Floods/mudflows (user-reported 2023-2025)", "verify", ""),
    (2025, "KGZ", "flood", "Floods/mudflows (user-reported 2023-2025)", "verify", "")],
    columns=["year", "country", "peril", "event", "status", "source_url"])
if "cat" not in st.session_state:
    st.session_state.cat = SEED.copy()
def force_group(counts):
    """Equal-size phase groups: n//4 years per phase, optimal assignment; the n%4 weakest years are left out (-1)."""
    from scipy.optimize import linear_sum_assignment
    counts = np.asarray(counts, float); n = len(counts); k = n // 4
    keep = np.sort(np.argsort(-counts.max(1), kind="stable")[:4 * k]); out = -np.ones(n, int)
    r, c = linear_sum_assignment(-counts[keep][:, np.repeat(np.arange(4), k)]); out[keep[r]] = c // k
    return out


CN = {"KGZ": "Kyrgyz Republic", "TJK": "Tajikistan"}

PH = {
 "worker": """protest strike unrest labor labour wage worker farmer peasant harvest crop famine hunger poverty drought flood mudflow earthquake quake avalanche
   landslide disaster epidemic plague disease outbreak pandemic covid migrant migration unemploy riot revolution uprising coup overthrow demonstrat rally oust
   resign refugee blackout shortage pension cold_wave frost heatwave wildfire rescue victims casualt displaced evacuat humanitarian""".split(),
 "warrior": """war wars warfare army military troops soldier border clash conflict attack bomb terror militant insurgen jihad taliban afghan ceasefire security defense
   defence weapon missile nuclear invasion invade shell shoot rebel hostage drone nato csto skirmish gunfire mercenar extremis hizb civil_war tension armed
   guerrilla warlord fighting fighter combat offensive battle airstrike blast explosion kill""".split(),
 "thinker": """reform constitution referendum court law education school university science scientist ideology history historic ancient empire heritage culture identity
   language religion islam muslim church mosque orthodox media press freedom journalist censorship election vote parliament human_rights intellectual academic nobel
   art film literature museum anniversary independence nationalis textbook alphabet script timur tamerlane unesco democra dissident propaganda rights ethnic
   minority conspiracy theory tradition sacred monument legacy philosoph""".split(),
 "trader": """trade investment investor dam energy export import loan gdp economy economic tariff bank corridor rogun gas oil pipeline price inflation currency ruble
   dollar tenge som somoni manat business market company deal contract railway road bridge infrastructure china belt eurasian eeu wto imf world_bank sanction
   gold mining mine cotton aluminium aluminum uranium tourism budget debt tax customs remittance privatiz stock fund ipo hydropower electricity cargo transit
   partnership summit""".split()}
EXACT = {"war", "wars", "oil", "gas", "tax", "art", "law", "aid", "dam", "ban", "row", "gdp", "imf", "eeu", "nato", "csto", "som", "fund", "mine", "kill", "vote", "road", "cold\\ wave"}
NEG = """war killed dead death crisis clash protest collapse default sanction arrest violence damage debt warn flood earthquake drought shortage attack bomb blast crash
   disaster fear threat dispute row tension fall plunge ban conflict unrest riot hunger famine poverty fraud corrupt jail prison deport crackdown accident cut loss ethnic
   terror hostage explosion wildfire epidemic outbreak blackout tragedy victim casualt expel oust coup dies clashes ceasefire_violat tumble slump invade invasion""".split()
POS = """agreement growth deal cooperation investment peace launch recovery aid opens boost win victory success celebrate treaty reform ally partnership expand rise record
   accord reconcil honour honor award festival milestone breakthrough relief rescue restore welcome signs unveil secure advance joint prosper revive""".split()

HAZ = {"earthquake": ["earthquake", "quake", "seismic"], "flood": ["flood", "mudflow", "glacier", "landslide"],
       "drought/cold": ["drought", "cold wave", "frost"]}


def _hit(w, k):
    k = k.replace("_", " ")
    return bool(re.search(r"\b" + re.escape(k) + (r"\b" if k in EXACT else ""), w))


def tag(h):
    w = h.lower(); sc = {p: sum(_hit(w, k) for k in ks) for p, ks in PH.items()}
    p = max(sc, key=sc.get) if max(sc.values()) else "none"
    pol = sum(_hit(w, k) for k in POS) - sum(_hit(w, k) for k in NEG)
    return p, ("positive" if pol > 0 else "negative" if pol < 0 else "neutral")


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_news(q):
    import requests, xml.etree.ElementTree as ET
    r = requests.get("https://news.google.com/rss/search", timeout=12,
                     params={"q": q + " when:1y", "hl": "en-US", "gl": "US", "ceid": "US:en"})
    return [(i.findtext("title"), i.findtext("pubDate")) for i in ET.fromstring(r.content).iter("item")]


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_usgs(y0):
    import requests
    r = requests.get("https://earthquake.usgs.gov/fdsnws/event/1/query", timeout=30, params={
        "format": "geojson", "starttime": f"{y0}-01-01", "minmagnitude": 5.5, "minlatitude": 36, "maxlatitude": 43.5,
        "minlongitude": 67, "maxlongitude": 81})
    return [(dt.datetime.utcfromtimestamp(f["properties"]["time"] / 1e3).year, f["properties"]["place"],
             f["properties"]["mag"]) for f in r.json()["features"]]


tabs = st.tabs(["1 · News oracle", "2 · Event catalog & cycles", "3 · ADB forecast 2026-28",
                "4 · Quantum resources", "5 · Challenge checklist"])

# ------------------------------------------------------------------ tab 1
with tabs[0]:
    st.subheader("Scrape recent news → phase/polarity tags → hazard signal")
    qs = {"KGZ": "Kyrgyzstan", "TJK": "Tajikistan"}
    manual = st.text_area("Optional: paste headlines (one per line, prefix 'KGZ|' or 'TJK|') if scraping is blocked", height=70)
    if st.button("Fetch / refresh news", type="primary"):
        rows = []
        for c, q in qs.items():
            try:
                rows += [(c, t, d) for t, d in fetch_news(q)]
            except Exception as e:
                st.warning(f"{CN[c]}: scrape failed ({e}). Use the paste box.")
        for ln in manual.splitlines():
            if "|" in ln: c, t = ln.split("|", 1); rows.append((c.strip().upper(), t.strip(), ""))
        df = pd.DataFrame(rows, columns=["country", "headline", "date"])
        if len(df):
            df[["phase", "polarity"]] = df.headline.apply(lambda h: pd.Series(tag(h)))
            for k, ks in HAZ.items(): df[k] = df.headline.str.lower().apply(lambda w: any(x in w for x in ks))
        st.session_state.news = df
    df = st.session_state.get("news", pd.DataFrame())
    if len(df):
        beta = st.slider("News sensitivity β (hazard multiplier = exp(β·S), clipped 0.67-1.5)", 0.0, 1.5, 0.5, 0.05)
        sig = {}
        for c in CN:
            d = df[(df.country == c) & (df.phase != "none")]
            S = ((d.polarity == "negative").sum() - (d.polarity == "positive").sum()) / max(len(d), 1)
            sig[c] = float(np.clip(math.exp(beta * S), .67, 1.5))
            st.markdown(f"**{CN[c]}**: {len(df[df.country == c])} headlines, {len(d)} phase-tagged, net-negativity S={S:+.2f} → news factor **{sig[c]:.2f}**; "
                        f"hazard mentions: " + ", ".join(f"{k} {int(df[df.country == c][k].sum())}" for k in HAZ))
            if len(d): st.bar_chart(pd.crosstab(d.phase, d.polarity))
        st.session_state.news_factor = sig
        st.dataframe(df, use_container_width=True, height=240)
        st.caption("Tagging is a transparent keyword lexicon so it can be audited and replaced. Report inter-rater agreement against hand labels before relying on it. "
                   "Free RSS gives ~1 year; for the 12-year window plug in GDELT next. Weather/seismic feeds are the next input (USGS button in tab 2 is a start).")

    # ---------------- 1997-2025 annual phase labelling across six countries
    st.divider()
    st.subheader("Annual news phase labels, 2026-1997: top 5 headlines per country-year")
    C6 = ["Tajikistan", "Kyrgyzstan", "Russia", "Uzbekistan", "Kazakhstan", "Turkmenistan"]
    YRS = list(range(1997, 2027))

    def fetch_year(country, y):
        import requests, xml.etree.ElementTree as ET
        for _ in range(2):
            try:
                r = requests.get("https://news.google.com/rss/search", timeout=12, params={
                    "q": f"{country} after:{y}-01-01 before:{y + 1}-01-01", "hl": "en-US", "gl": "US", "ceid": "US:en"})
                return [i.findtext("title") for i in ET.fromstring(r.content).iter("item")][:5]
            except Exception:
                pass
        return []

    upl = st.file_uploader("Fallback: upload headlines CSV (country,year,headline)", key="hl_up")
    if st.button("Scrape 2026-1997 (180 requests, about a minute)") or upl:
        if upl:
            h = pd.read_csv(upl)
        else:
            from concurrent.futures import ThreadPoolExecutor
            jobs = [(c, y) for c in C6 for y in YRS]; bar = st.progress(0.0)
            with ThreadPoolExecutor(8) as ex_:
                res = []
                for i, r_ in enumerate(ex_.map(lambda j: fetch_year(*j), jobs)):
                    res.append(r_); bar.progress((i + 1) / len(jobs))
            h = pd.DataFrame([(c, y, t) for (c, y), r_ in zip(jobs, res) for t in r_], columns=["country", "year", "headline"])
        st.session_state.hl = h
    h = st.session_state.get("hl")
    if h is not None and len(h):
        h = h.copy(); h[["phase", "polarity"]] = h.headline.apply(lambda x: pd.Series(tag(x)))
        P4 = E.PHASES

        def ev(d):  # phase counts and net polarity per phase
            w_ = np.clip(1 - 0.1 * np.arange(len(d)), .5, 1); cnt = np.array([w_[(d.phase == p).values].sum() for p in P4])
            pol = np.array([((d.phase == p) & (d.polarity == "positive")).sum() - ((d.phase == p) & (d.polarity == "negative")).sum() for p in P4])
            return cnt, pol, int(((d.polarity == "positive").sum() - (d.polarity == "negative").sum()))

        def lab(p, pol, allpol):
            s = pol if pol != 0 else allpol
            return ("positive " if s > 0 else "negative " if s < 0 else "neutral ") + P4[p]

        cols = C6; data = {}
        for y in YRS:
            for c in cols:
                d = h[(h.year == y) & ((h.country == c) | (c == "ALL SIX"))]
                data[(y, c)] = ev(d) if len(d) else (np.zeros(4), np.zeros(4, int), 0)
        raw = pd.DataFrame({c: [("no data" if data[(y, c)][0].sum() == 0 else lab(int(np.argmax(data[(y, c)][0])), data[(y, c)][1][int(np.argmax(data[(y, c)][0]))], data[(y, c)][2])) for y in YRS] for c in cols}, index=YRS)
        forced, sizes = {}, {}
        for c in cols:
            cn = np.array([data[(y, c)][0] for y in YRS]); g_ = force_group(cn); out = []
            for i, y in enumerate(YRS):
                if g_[i] < 0: out.append("(left out)"); continue
                p = int(g_[i]); out.append(lab(p, data[(y, c)][1][p], data[(y, c)][2]) + ("" if cn[i, p] > 0 else " *"))
            forced[c] = out; sizes[c] = pd.Series(g_).map(lambda v: "left out" if v < 0 else P4[v]).value_counts()
        for c in C6:  # years with no phase evidence copy the nearest year that has a label
            ok = [y for y in YRS if data[(y, c)][0].sum() > 0]
            for y in YRS:
                if ok and y not in ok:
                    n_ = min(ok, key=lambda z: (abs(z - y), z)); raw.loc[y, c] = raw.loc[n_, c] + " *"
        forced_on = st.checkbox("Force equal-size phase groups (same number of years per phase)", False)
        asc = st.radio("Year order", ["2026 → 1997", "1997 → 2026"], horizontal=True).startswith("1997")
        ft = pd.DataFrame(forced, index=YRS)
        tbl = (ft if forced_on else raw).sort_index(ascending=asc).rename_axis("Year").reset_index()
        tbl.columns = ["Year"] + C6
        for c in C6: tbl[c] = tbl[c].astype(str).str.title()
        COL = {("worker", "positive"): ("#FFE600", "#000"), ("worker", "neutral"): ("#FFF8C4", "#000"), ("worker", "negative"): ("#C9A400", "#000"),
               ("warrior", "positive"): ("#FF9EC4", "#000"), ("warrior", "neutral"): ("#F8C9C9", "#000"), ("warrior", "negative"): ("#D62828", "#fff"),
               ("thinker", "positive"): ("#3B82F6", "#fff"), ("thinker", "neutral"): ("#CFE3FF", "#000"), ("thinker", "negative"): ("#0B2A6F", "#fff"),
               ("trader", "positive"): ("#A6E22E", "#000"), ("trader", "neutral"): ("#D5F0D5", "#000"), ("trader", "negative"): ("#146C2E", "#fff")}

        def paint(v):
            w_ = v.lower() if isinstance(v, str) else ""
            for (p, pol), (bg, fg) in COL.items():
                if p in w_ and pol in w_: return f"background-color:{bg};color:{fg}"
            return "color:#888"
        sty = tbl.style.map(paint, subset=tbl.columns[1:]) if hasattr(tbl.style, "map") else tbl.style.applymap(paint, subset=tbl.columns[1:])
        st.markdown(" ".join(f"<span style='background:{bg};color:{fg};padding:2px 6px;border-radius:4px;font-size:12px'>{pol} {p}</span>" for (p, pol), (bg, fg) in COL.items()), unsafe_allow_html=True)
        st.dataframe(sty, use_container_width=True, hide_index=True, height=600)
        if forced_on:
            st.caption(f"Equal groups: {len(YRS) // 4} years per phase per country; {len(YRS) % 4} weakest year(s) left out ({len(YRS)} is not divisible by 4). `*` = no headline supported that phase; filled only to equalise sizes.")
            st.dataframe(pd.DataFrame(sizes).fillna(0).astype(int).T, use_container_width=True)
        st.download_button("Download forced-group table (CSV)", ft.to_csv(), "forced_phase_groups.csv")
        with st.expander("Headlines used"): st.dataframe(h, use_container_width=True)
        st.caption("A `*` in the plain table means no headline matched any phase keyword, so the cell copies the nearest year (earlier year on ties) that had a real label. Coverage of pre-2005 news in Google News is thin. Upload a headline CSV (e.g. from an archive you trust) to replace them. "
                   "Forced equal-size groups ignore chronological order, so they test whether phases are populated evenly, not whether the order worker→warrior→thinker→trader holds.")

# ------------------------------------------------------------------ tab 2
with tabs[1]:
    st.subheader("Historical disaster catalog (editable) and cycle test")
    st.warning("Rows marked 'verify' came from the team brief and are not source-checked. Add a source URL or delete them. "
               "The fit is only as real as this table.")
    c1, c2 = st.columns(2)
    if c1.button("Add USGS M5.5+ quakes (36-43.5N, 67-81E) from 1900"):
        try:
            new = pd.DataFrame([(y, "REGION", "earthquake", f"M{m} {p}", "USGS", "earthquake.usgs.gov") for y, p, m in fetch_usgs(1900)],
                               columns=st.session_state.cat.columns)
            st.session_state.cat = pd.concat([st.session_state.cat, new]); st.success(f"{len(new)} quakes added. Assign country 'KGZ' or 'TJK' per row.")
        except Exception as e: st.error(e)
    up = c2.file_uploader("Or upload CSV (year,country,peril,event,status,source_url)")
    if up: st.session_state.cat = pd.read_csv(up)
    st.session_state.cat = st.data_editor(st.session_state.cat, num_rows="dynamic", use_container_width=True)
    cat = st.session_state.cat

    st.markdown("**Cycle parameters** (phase order: worker → warrior → thinker → trader; anchor = first year of the chosen phase)")
    cfg = {}
    for c, (L0, a0, ap0) in {"KGZ": (14, 2020, 0), "TJK": (18, 1998, 2)}.items():
        a, b, d, e = st.columns(4)
        L = a.number_input(f"{c} phase length (yrs, 12-40 allowed)", 12, 40, L0, key=f"L{c}")
        an = b.number_input(f"{c} anchor year", 1000, 2030, a0, key=f"a{c}")
        ap = d.selectbox(f"{c} anchor phase", range(4), ap0, format_func=lambda i: E.PHASES[i], key=f"p{c}")
        y0 = e.number_input(f"{c} fit start year", 1000, 2020, 1900, key=f"y{c}")
        cfg[c] = (L, an, ap, y0)
    split = st.number_input("Out-of-sample split year (fit before, score after)", 1950, 2024, 2016)
    fit = {}
    for c, (L, an, ap, y0) in cfg.items():
        ev = cat[(cat.country == c)].year.astype(int).values
        if len(ev) < 3: st.info(f"{CN[c]}: need ≥3 catalog events to fit."); continue
        th, gain, cnt, expo = E.cycle_stat(ev, y0, 2025, an, ap, L)
        obs, null, p = E.null_test(ev, y0, 2025, an, ap, L)
        oos = E.oos_gain(ev, y0, split, 2025, an, ap, L)
        fit[c] = th
        st.markdown(f"### {CN[c]}")
        st.dataframe(pd.DataFrame({"phase": E.PHASES, "events": cnt, "years": expo, "θ (shrunk rate ratio)": th.round(2)}), hide_index=True)
        st.write(f"LL gain vs constant: **{obs:.2f}** · phase-shift null p = **{p:.3f}** (share of random start dates fitting as well) · "
                 f"out-of-sample LL gain/yr = **{oos:+.3f}** ({'cycle beats constant' if oos > 0 else 'cycle does NOT beat constant'})")
        st.bar_chart(pd.Series(null, name="null LL gain").round(2).value_counts().sort_index())
    st.session_state.fit, st.session_state.cfg = fit, cfg
    st.caption("A cycle is only evidence if p is small AND the out-of-sample gain is positive. With few events, expect weak tests; the app reports that rather than hiding it.")

# ------------------------------------------------------------------ tab 3
with tabs[2]:
    st.subheader("3-year ADB term 2026-2028: cycle × news-modulated vs benchmark")
    fit, cfg = st.session_state.get("fit", {}), st.session_state.get("cfg", {})
    nf = st.session_state.get("news_factor", {"KGZ": 1.0, "TJK": 1.0})
    use_cycle = st.checkbox("Apply cycle θ (from tab 2 fit)", True); use_news = st.checkbox("Apply news factor (tab 1)", True)
    cap = st.slider("Clip total multiplier", 1.0, 4.0, 2.0, .1)
    g = []
    for y in (2026, 2027, 2028):
        row = []
        for c in ("KGZ", "TJK"):
            m = 1.0
            if use_cycle and c in fit:
                L, an, ap, _ = cfg[c]; m *= fit[c][int(E.phase_of(y, an, ap, L))]
            if use_news: m *= nf.get(c, 1.0)
            row.append(float(np.clip(m, 1 / cap, cap)))
        g.append(tuple(row))
    st.dataframe(pd.DataFrame(g, index=[2026, 2027, 2028], columns=["KGZ multiplier", "TJK multiplier"]).round(3))
    scn = st.selectbox("Scenario", list(E.SCENARIOS))
    ex, base = E.run_exact(scn, g), E.run_exact(scn)
    ref = np.array(E.TABLE5[scn])
    out = pd.DataFrame({"Table 5 (published)": ref, "Exact, constant (pipeline check)": base, "Oracle 2026-28 (exact)": ex}, index=E.TARGETS)
    out["Oracle / Table 5 −1"] = ex / ref - 1; out["log10 ratio"] = np.log10(np.maximum(ex, 1e-12) / ref)
    st.dataframe(out.style.format({"Table 5 (published)": "{:.6g}", "Exact, constant (pipeline check)": "{:.6g}", "Oracle 2026-28 (exact)": "{:.6g}",
                                   "Oracle / Table 5 −1": "{:+.1%}", "log10 ratio": "{:+.3f}"}), use_container_width=True)
    st.caption("Column 2 vs 1 should agree to rounding. Expected loss is unchanged by dependence; the joint targets move with the multipliers.")
    st.markdown("**All five scenarios, relative deviation of Oracle from Table 5** (ordering check: independent < base < common-shock)")
    st.dataframe(pd.DataFrame({s: E.run_exact(s, g) / np.array(E.TABLE5[s]) - 1 for s in E.SCENARIOS}, index=E.TARGETS).style.format("{:+.1%}"))

    st.markdown("#### Samplers at fixed budget (classical baseline vs daily-flip circuit simulation)")
    N = st.select_slider("Paths N", [10_000, 50_000, 200_000, 1_000_000], 50_000)
    if st.button("Run samplers"):
        with st.spinner("sampling..."):
            mc = E.mc_inversion(scn, g, N); dly = E.mc_daily(scn, g, min(N, 100_000), seed=1)
        tab = pd.DataFrame({"Exact": ex, "MC inversion": mc, "Daily Ry-flip sampler": dly}, index=E.TARGETS)
        tab["MC rel err"] = mc / np.maximum(ex, 1e-15) - 1; tab["Flip rel err"] = dly / np.maximum(ex, 1e-15) - 1
        st.dataframe(tab.style.format("{:.6g}", subset=tab.columns[:3]).format("{:+.1%}", subset=tab.columns[3:]))
        st.caption(f"P(both exhausted) ≈ {ex[4]:.1e}: expect ~{N * ex[4]:.1f} hits at N={N:,}. This rare-tail noise is the bottleneck the challenge targets. "
                   "The flip sampler uses p=sin²(θ/2), the measurement probability of an Ry(θ) gate, so it is exactly simulable classically: no quantum advantage claimed at this stage.")

# ------------------------------------------------------------------ tab 4
with tabs[3]:
    st.subheader("Resource estimate (planning-level, assumptions explicit)")
    n = st.slider("Countries n", 2, 12, 2); rel = st.select_slider("Target relative error on tail", [0.5, 0.2, 0.1, 0.05], 0.1)
    p = st.number_input("Tail probability", value=3.2e-5, format="%.1e"); chi = st.slider("MPS bond dimension χ for loading", 2, 64, 8)
    per_year = math.ceil(n * math.log2(10)); data_q = 3 * per_year; acc_q = n * 4 + 2; q_total = data_q + acc_q + 1 + math.ceil(math.log2(max(n, 2))) + 4
    M = math.pi / (4 * rel * p); N_mc = (1 - p) / (p * rel ** 2)
    g2q = M * (2 * (3 * n * chi ** 2 * 4 * 2) + 60 * n)
    st.table(pd.DataFrame({"item": ["Annual state space", "Logical qubits (3 yrs + accumulators + objective + ancilla)", "Amplitude-estimation oracle calls ≈ π/(4εp)",
                                    "Classical MC samples for same relative error", "Two-qubit gates (rough, MPS loading + comparator)", "Shots / readout"],
                           "value": [str(x) for x in [f"10^{n} = {10 ** n:,}", q_total, f"{M:,.0f}", f"{N_mc:,.0f}", f"{g2q:.2e}", "1 per iterative-AE round (~10^2 rounds)"]]}))
    st.caption("Fault-tolerant regime: gate counts imply error-corrected hardware. For NISQ, use the tensor-network/Born-machine sampler plus importance sampling instead. "
               "Replace χ with the value your fit actually needs.")

# ------------------------------------------------------------------ tab 5
with tabs[4]:
    st.subheader("Challenge requirements → status")
    st.table(pd.DataFrame([
        ("Reproduce exact Table 5 / reference values", "Done", "Tab 3 column 2 matches; engine uses the benchmark's CTMC + convolution"),
        ("Five targets × five scenarios", "Done", "Tab 3"),
        ("Compare with classical baselines", "Partial", "Plain MC done; add Sobol, stratified, importance (spec in brief step 9)"),
        ("Quantum/quantum-inspired method", "Prototype", "Daily Ry-flip simulation; next: MPS/tensor-network joint distribution, amplitude estimation on the tail"),
        ("Real-data input", "Partial", "News scrape + USGS; catalog rows flagged 'verify' must be sourced"),
        ("Falsifiable cycle layer", "Done", "Phase-shift null test + out-of-sample score (tab 2)"),
        ("Scaling argument to larger portfolios", "Partial", "Tab 4 estimate; add n=5 enumeration vs sampling error curve"),
        ("Resource estimation (qubits, depth, 2q gates, shots)", "Partial", "Tab 4; needs circuit-level numbers"),
        ("Phase 2 plan, team, bottleneck analysis, business case", "To write", "Man-made perils (war, financial) and personal/global insurance as extra peril units in Eq. (1)"),
        ("Source code + environment + AI-use disclosure", "To write", "Pin requirements.txt; state that Claude assisted with this code")],
        columns=["Requirement", "Status", "Where / next step"]))
