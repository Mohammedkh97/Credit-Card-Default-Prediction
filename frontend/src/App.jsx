import { useState } from 'react';
import './index.css';

function App() {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const initialForm = {
    LIMIT_BAL: 50000,
    SEX: "1",
    EDUCATION: "2",
    MARRIAGE: "1",
    AGE: 30,
    PAY_0: 0, PAY_2: 0, PAY_3: 0, PAY_4: 0, PAY_5: 0, PAY_6: 0,
    BILL_AMT1: 50000, BILL_AMT2: 48000, BILL_AMT3: 45000,
    BILL_AMT4: 40000, BILL_AMT5: 35000, BILL_AMT6: 30000,
    PAY_AMT1: 2000, PAY_AMT2: 2000, PAY_AMT3: 2000,
    PAY_AMT4: 2000, PAY_AMT5: 2000, PAY_AMT6: 2000
  };

  const [formData, setFormData] = useState(initialForm);

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData(prev => ({ ...prev, [name]: Number(value) || value }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);

    // Data formatting for the API expected types
    const payload = { ...formData };
    payload.SEX = String(payload.SEX);
    payload.EDUCATION = String(payload.EDUCATION);
    payload.MARRIAGE = String(payload.MARRIAGE);
    
    // Numbers
    ['LIMIT_BAL', 'AGE', 
     'PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6',
     'BILL_AMT1','BILL_AMT2','BILL_AMT3','BILL_AMT4','BILL_AMT5','BILL_AMT6',
     'PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6'].forEach(key => {
        payload[key] = Number(payload[key]);
     });

    try {
      // Assuming API connects either locally or via docker route
      const baseUrl = import.meta.env.VITE_API_URL || 'http://localhost:8000';
      const response = await fetch(`${baseUrl}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      
      if (!response.ok) throw new Error("Failed to get prediction from server");
      
      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      <header className="header">
        <h1>RiskSense™ Ai</h1>
        <p>Advanced Credit Default Prediction System</p>
      </header>

      <main className="layout-grid">
        <section className="glass-panel">
          <form onSubmit={handleSubmit} className="form-grid">
            
            <div className="form-group full-width">
              <label>Credit Limit (NT$)</label>
              <input type="number" name="LIMIT_BAL" value={formData.LIMIT_BAL} onChange={handleChange} required />
            </div>

            <div className="form-group">
              <label>Gender (1=M, 2=F)</label>
              <select name="SEX" value={formData.SEX} onChange={handleChange}>
                <option value="1">Male</option>
                <option value="2">Female</option>
              </select>
            </div>

            <div className="form-group">
              <label>Education</label>
              <select name="EDUCATION" value={formData.EDUCATION} onChange={handleChange}>
                <option value="1">Graduate School</option>
                <option value="2">University</option>
                <option value="3">High School</option>
                <option value="4">Others</option>
              </select>
            </div>

            <div className="form-group">
              <label>Marriage</label>
              <select name="MARRIAGE" value={formData.MARRIAGE} onChange={handleChange}>
                <option value="1">Married</option>
                <option value="2">Single</option>
                <option value="3">Others</option>
              </select>
            </div>

            <div className="form-group">
              <label>Age</label>
              <input type="number" name="AGE" value={formData.AGE} onChange={handleChange} min="18" max="100" />
            </div>

            {/* Payment Status section */}
            <div className="form-group full-width">
              <h3 style={{marginTop: '1rem', marginBottom: '0.5rem', color: '#60a5fa'}}>Repayment Status (Months Delayed)</h3>
            </div>
            {[0, 2, 3, 4, 5, 6].map((m, i) => (
              <div className="form-group" key={`pay_${m}`}>
                <label>Month {6-i} Status (-1=Paid, 1+=Delay)</label>
                <input type="number" name={`PAY_${m}`} value={formData[`PAY_${m}`]} onChange={handleChange} />
              </div>
            ))}

            {/* Bill Amounts */}
            <div className="form-group full-width">
              <h3 style={{marginTop: '1rem', marginBottom: '0.5rem', color: '#60a5fa'}}>Bill Statement & Payment Amounts (NT$)</h3>
            </div>
            
            {[1, 2, 3, 4, 5, 6].map(i => (
              <div key={`amt_${i}`} style={{display: 'contents'}}>
                <div className="form-group">
                  <label>M{7-i} Bill Statement</label>
                  <input type="number" name={`BILL_AMT${i}`} value={formData[`BILL_AMT${i}`]} onChange={handleChange} />
                </div>
                <div className="form-group">
                  <label>M{7-i} Previous Payment</label>
                  <input type="number" name={`PAY_AMT${i}`} value={formData[`PAY_AMT${i}`]} onChange={handleChange} />
                </div>
              </div>
            ))}

            <div className="form-group full-width">
              <button type="submit" className="submit-btn" disabled={loading}>
                {loading ? 'Analyzing Risk Profile...' : 'Analyze Client Risk'}
              </button>
            </div>
          </form>
        </section>

        <aside className="glass-panel result-panel">
          {loading && <div className="spinner"></div>}
          
          {!loading && !result && !error && (
            <div className="result-placeholder">
              Enter client data to view AI-driven risk assessment.
            </div>
          )}

          {error && <div className="error-msg">{error}</div>}

          {result && (
            <>
              <h3>Risk Assessment</h3>
              <div className={`risk-circle ${result.prediction === 1 ? 'risk-high' : 'risk-low'}`}>
                <h2>{result.prediction === 1 ? 'High' : 'Low'}</h2>
                <p>Default Probability</p>
              </div>
              
              <div style={{width: '100%', marginTop: '2rem'}}>
                <div style={{display: 'flex', justifyContent: 'space-between', marginBottom: '0.5rem'}}>
                  <span>Confidence Score</span>
                  <span>{(result.probability * 100).toFixed(1)}%</span>
                </div>
                <div className="prob-bar-bg">
                  <div 
                    className="prob-bar-fill" 
                    style={{
                      width: `${result.probability * 100}%`,
                      background: result.prediction === 1 ? 'var(--danger)' : 'var(--success)'
                    }}
                  ></div>
                </div>
              </div>
            </>
          )}
        </aside>
      </main>
    </div>
  );
}

export default App;
