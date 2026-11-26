export default function AboutPage() {
  return (
    <div className="page narrow prose">
      <h2>About RESQ-X</h2>
      <p>
        RESQ-X is a research prototype of a decision-support system for emergency ambulance and hospital dispatch. For every call
        it tries each nearby ambulance with each hospital, simulates 300 possible futures per pair (“what if we send this one
        there?”) and recommends the pair with the best risk-adjusted time to hospital handover. A human dispatcher makes the final
        decision.
      </p>

      <h3>What is real and what is simulated</h3>
      <table className="grid">
        <tbody>
          <tr><td>Real</td><td>Bengaluru road network and hospital / fire-station locations (OpenStreetMap); NYC EMS records used to train the travel-time model and to set call timing, severity mix and scene times.</td></tr>
          <tr><td>Simulated</td><td>Ambulance fleet, hospital capacity and load, patients, call locations, Bengaluru congestion levels. All synthetic parameters are listed in config/base.yaml.</td></tr>
          <tr><td>Not connected</td><td>No real ambulances, hospitals or patient data are used or contacted.</td></tr>
        </tbody>
      </table>

      <h3>How the system is built</h3>
      <ul>
        <li><b>Engine (Python):</b> SimPy simulator, XGBoost travel-time model with conformal 90% intervals, RESQ-X Monte Carlo decision engine, baselines and experiments.</li>
        <li><b>API (FastAPI):</b> runs the real engine on request and returns routes, decisions and metrics as JSON.</li>
        <li><b>Frontend (Next.js + deck.gl):</b> replays the run on the map, shows each decision and compares policies side by side.</li>
      </ul>

      <h3>Policies</h3>
      <ul>
        <li><b>P1 Nearest:</b> nearest free ambulance to the nearest hospital (common practice).</li>
        <li><b>P2 Myopic ETA:</b> lowest ML-predicted arrival time. Makes the same choices as P1, because the prediction depends on the call, not on which ambulance goes.</li>
        <li><b>P3 Expected-only:</b> RESQ-X rollouts scored on expected time only.</li>
        <li><b>P4 RESQ-X:</b> rollouts scored on expected time plus tail risk (CVaR).</li>
        <li><b>P5 Oracle:</b> knows the future; an upper bound, not a real policy.</li>
      </ul>

      <h3>Limitations</h3>
      <ul>
        <li>The travel-time model learns NYC patterns; they are transferred to Bengaluru roads. Absolute Bengaluru times are approximate.</li>
        <li>Hospital capacity and load are synthetic. By default RESQ-X’s hospital model uses the same walk-in rates as the simulated hospitals; the sensitivity test shows the gain also holds when the true walk-in rate is 30% higher or lower than RESQ-X believes.</li>
        <li>The gain of RESQ-X comes from being hospital-aware (the what-if rollouts). The CVaR risk term (β = 1, chosen on tuning seeds) did not help on the test seeds, and in the combined-stress scenario it was worse than expected-time-only scoring.</li>
        <li>Under combined stress (surge + overload + shortage + noisier traffic) RESQ-X is not significantly better than nearest dispatch.</li>
        <li>Regret is measured per call and ignores knock-on effects on later calls.</li>
        <li>Ambulances can only be re-dispatched once back at base.</li>
      </ul>
    </div>
  );
}
