// src/App.tsx
import { useEffect, useMemo, useState } from "react";
import { fetchFusion, FusionResponse, FusionRow, fmt, dash } from "./api";
import "./App.css";

function pctStr(x?: number) {
  if (x === undefined || x === null || Number.isNaN(x)) return "—";
  return `${(x * 100).toFixed(0)}%`;
}
function top3Contrib(c?: Record<string, number>) {
  if (!c) return "—";
  const pairs = Object.entries(c).sort((a, b) => (b[1] ?? 0) - (a[1] ?? 0)).slice(0, 3);
  if (!pairs.length) return "—";
  return pairs.map(([k, v]) => `${k}=${(v * 100).toFixed(0)}%`).join(", ");
}
function RiskPill({ label }: { label?: string }) {
  const l = (label ?? "").toLowerCase();
  const cls = l === "alto" ? "pill pill-red" : l === "medio" ? "pill pill-amber" : "pill pill-green";
  return <span className={cls}>{label ?? "—"}</span>;
}

export default function App() {
  const [station, setStation] = useState("aotizhongxin");
  const [topk, setTopk] = useState(12);
  const [who, setWho] = useState(false);
  const [extras, setExtras] = useState(true);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [data, setData] = useState<FusionResponse | null>(null);
  const [expanded, setExpanded] = useState<number | null>(null);

  const getData = async () => {
    try {
      setLoading(true); setErr(null);
      const res = await fetchFusion({ station, topk, who, extras });
      setData(res);
    } catch (e: any) {
      setErr(e?.message ?? "Error");
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => { getData(); }, []); // carga inicial

  const metaText = useMemo(() => {
    if (!data) return "";
    const { station, rows, date_from, date_to } = data.meta;
    const a = date_from ? new Date(date_from).toISOString().slice(0, 19).replace("T", " ") : "—";
    const b = date_to ? new Date(date_to).toISOString().slice(0, 19).replace("T", " ") : "—";
    return `estación=${station} | filas=${rows} | desde=${a} hasta=${b}`;
  }, [data]);

  return (
    <div className="wrap">
      <header className="hdr">
        <h1>Fusión Híbrido + PRSA</h1>
        <div className="toolbar">
          <label>Estación:
            <input value={station} onChange={(e) => setStation(e.target.value)} />
          </label>
          <label>TopK:
            <input type="number" min={1} max={500} value={topk}
                   onChange={(e) => setTopk(parseInt(e.target.value || "12", 10))}
                   style={{ width: 80 }} />
          </label>
          <label className="chk">
            <input type="checkbox" checked={who} onChange={(e) => setWho(e.target.checked)} />
            OMS
          </label>
          <label className="chk">
            <input type="checkbox" checked={extras} onChange={(e) => setExtras(e.target.checked)} />
            Detalles (tendencia/CF)
          </label>
          <button onClick={getData} disabled={loading}>Actualizar</button>
        </div>
      </header>

      {loading && <div className="box">Cargando…</div>}
      {err && <div className="box err">Error: {err}</div>}

      {data && !loading && (
        <>
          <div className="meta">Meta: {metaText}</div>

          {/* TABLA PRINCIPAL */}
          <div className="table-scroll">
            <table className="tbl">
              <thead>
                <tr>
                  <th></th><th>datetime</th>
                  <th>PM25</th><th>PM10</th><th>SO2</th><th>NO2</th><th>O3</th><th>CO</th>
                  <th>temp_C</th><th>wind_ms</th><th>rh_pct</th><th>pressure_hPa</th><th>rain_mm</th>
                  <th>risk_index</th><th>risk_label</th><th>conf.</th><th>disp_mult</th>
                  <th>fuzzy_low</th><th>fuzzy_med</th><th>fuzzy_high</th>
                  <th>top-3 contrib.</th>
                </tr>
              </thead>
              <tbody>
                {data.rows.map((r: FusionRow, i) => {
                  const open = expanded === i;
                  return (
                    <FragmentRow
                      key={i} row={r} open={open}
                      onToggle={() => setExpanded(open ? null : i)}
                      whoFlag={who}
                    />
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* NARRATIVA */}
          <section className="narr">
            <h2>Narrativa</h2>
            <ul>{data.narrative.map((line, i) => <li key={i}>{line}</li>)}</ul>
          </section>

          {/* EXPLICABILIDAD (importancias) */}
          {data.meta.importances && (
            <section className="narr">
              <h2>Explicabilidad (importancias promedio)</h2>
              <div className="table-scroll">
                <table className="tbl">
                  <thead><tr><th>feature</th><th>importance</th></tr></thead>
                  <tbody>
                    {data.meta.importances.map((d, i) => (
                      <tr key={i}><td>{d.feature}</td><td>{fmt(d.importance, 6)}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* CONSOLA (logs) */}
          {data.meta.logs && (
            <section className="narr">
              <h2>Consola</h2>
              <pre style={{ whiteSpace: "pre-wrap" }}>{data.meta.logs.join("\n")}</pre>
            </section>
          )}
        </>
      )}
    </div>
  );
}

function FragmentRow({
  row, open, onToggle, whoFlag
}: { row: FusionRow; open: boolean; onToggle: () => void; whoFlag: boolean; }) {
  return (
    <>
      <tr className="tr-main" onClick={onToggle}>
        <td className="td-expander">{open ? "▾" : "▸"}</td>
        <td>{dash(row.datetime?.slice(0, 19))}</td>

        {/* contaminantes */}
        <td>{fmt(row.PM25, 3)}</td><td>{fmt(row.PM10, 3)}</td><td>{fmt(row.SO2, 3)}</td>
        <td>{fmt(row.NO2, 3)}</td><td>{fmt(row.O3, 3)}</td><td>{fmt(row.CO, 3)}</td>

        {/* meteo */}
        <td>{fmt(row.temp_C, 1)}</td><td>{fmt(row.wind_ms, 1)}</td><td>{fmt(row.rh_pct, 0)}</td>
        <td>{fmt(row.pressure_hPa, 1)}</td><td>{fmt(row.rain_mm, 1)}</td>

        {/* índice y fuzzy */}
        <td><b>{fmt(row.risk_index, 2)}</b></td>
        <td><RiskPill label={row.risk_label} /></td>
        <td>{fmt(row.confidence, 2)}</td>
        <td>{fmt(row.disp_mult, 2)}</td>

        <td>{fmt(row.fuzzy_low, 2)}</td><td>{fmt(row.fuzzy_med, 2)}</td><td>{fmt(row.fuzzy_high, 2)}</td>

        <td>{top3Contrib(row.contrib_pct)}</td>
      </tr>

      {open && (
        <tr className="tr-detail">
          <td></td>
          <td colSpan={20}>
            <div className="detail-grid">
              <div>
                <h4>Explicación</h4>
                <p>{row.explanation ?? "—"}</p>
              </div>

              <div>
                <h4>Contribuciones</h4>
                <ul className="kv">
                  {row.contrib_pct
                    ? Object.entries(row.contrib_pct)
                        .sort((a,b)=> (b[1]??0)-(a[1]??0))
                        .map(([k,v]) => <li key={k}><span>{k}</span><b>{pctStr(v)}</b></li>)
                    : <i>—</i>}
                </ul>
              </div>

              <div>
                <h4>Tendencia</h4>
                <ul className="kv">
                  <li><span>slope 3h</span><b>{fmt(row.slopes?.s3, 2)}</b></li>
                  <li><span>slope 6h</span><b>{fmt(row.slopes?.s6, 2)}</b></li>
                  <li><span>slope 12h</span><b>{fmt(row.slopes?.s12, 2)}</b></li>
                </ul>
                <div className="kv-inline">
                  <span>Prob. excedencia</span>
                  <b>{row.p_ex !== undefined ? `${(row.p_ex * 100).toFixed(0)}%` : "—"}</b>
                </div>
              </div>

              {row.counterfactual && (
                <div>
                  <h4>Contrafactual</h4>
                  <p>
                    Si <b>{row.counterfactual.dominante}</b> ↓ <b>{fmt(row.counterfactual.disminuir, 1)} {row.counterfactual.unidad}</b>
                    {" "} (→ {fmt(row.counterfactual.objetivo, 1)} {row.counterfactual.unidad}), el índice caería ≤ 0.60
                  </p>
                </div>
              )}

              {whoFlag && (
                <div className="who">
                  <h4>Comparación OMS</h4>
                  {row.who && row.who.length
                    ? <ul>{row.who.map((w,i)=><li key={i}>{w}</li>)}</ul>
                    : <i>—</i>}
                </div>
              )}
            </div>
          </td>
        </tr>
      )}
    </>
  );
}
