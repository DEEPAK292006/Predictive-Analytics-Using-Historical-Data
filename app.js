// FutureStore Analytics - Predictive Forecasting App Driver

// State variables
let historicalData = [];
let modelResults = {
    trainPredictions: [],
    testPredictions: [],
    futureForecast: [],
    metrics: { r2: 0, mae: 0, rmse: 0 },
    residuals: []
};
let mainChart = null;
let currentView = 'main'; // 'main' or 'residuals'

// DOM Elements
const trendSlopeInput = document.getElementById('trend-slope');
const trendSlopeVal = document.getElementById('trend-slope-val');
const noiseLevelInput = document.getElementById('noise-level');
const noiseLevelVal = document.getElementById('noise-level-val');
const seasonWeeklyCheck = document.getElementById('season-weekly');
const seasonAnnualCheck = document.getElementById('season-annual');
const promoSpikesCheck = document.getElementById('promo-spikes');
const regenerateDataBtn = document.getElementById('regenerate-data-btn');

const modelSelect = document.getElementById('model-select');
const polySettings = document.getElementById('poly-settings');
const polyDegreeInput = document.getElementById('poly-degree');
const polyDegreeVal = document.getElementById('poly-degree-val');
const smaSettings = document.getElementById('sma-settings');
const smaWindowInput = document.getElementById('sma-window');
const smaWindowVal = document.getElementById('sma-window-val');
const hwSettings = document.getElementById('hw-settings');
const hwAlphaInput = document.getElementById('hw-alpha');
const hwAlphaVal = document.getElementById('hw-alpha-val');
const hwBetaInput = document.getElementById('hw-beta');
const hwBetaVal = document.getElementById('hw-beta-val');
const hwGammaInput = document.getElementById('hw-gamma');
const hwGammaVal = document.getElementById('hw-gamma-val');

const trainSplitInput = document.getElementById('train-split');
const trainSplitVal = document.getElementById('train-split-val');
const forecastHorizonInput = document.getElementById('forecast-horizon');
const forecastHorizonVal = document.getElementById('forecast-horizon-val');

const metricR2 = document.getElementById('metric-r2');
const metricMAE = document.getElementById('metric-mae');
const metricRMSE = document.getElementById('metric-rmse');

const chartBtnMain = document.getElementById('chart-btn-main');
const chartBtnResiduals = document.getElementById('chart-btn-residuals');
const dataStatus = document.getElementById('data-status');

// Tab links
const tabLinks = document.querySelectorAll('.tab-link');
const tabContents = document.querySelectorAll('.tab-content');

// Helper: Normal distribution random generator (Box-Muller transform)
function randomNormal(mean = 0, stdDev = 1) {
    const u1 = 1 - Math.random(); // Subtraction to avoid 0
    const u2 = Math.random();
    const randStdNormal = Math.sqrt(-2.0 * Math.log(u1)) * Math.sin(2.0 * Math.PI * u2);
    return mean + stdDev * randStdNormal;
}

// Generate daily dataset
function generateDataset() {
    const data = [];
    const startDate = new Date('2023-01-01');
    const totalDays = 1096; // 3 years (2023, 2024, 2025)
    
    const slopeVal = parseFloat(trendSlopeInput.value);
    const noiseVal = parseFloat(noiseLevelInput.value);
    
    // Mapping controls to equations
    const baseDemand = 150.0;
    const trendFactor = (slopeVal / 50.0) * (50.0 / 365.0); // 50 sales growth/year at default (50)
    const stdDev = (noiseVal / 40.0) * 12.0; // stddev=12.0 at default (40)
    
    const useWeekly = seasonWeeklyCheck.checked;
    const useAnnual = seasonAnnualCheck.checked;
    const usePromos = promoSpikesCheck.checked;
    
    // Seeded-like simple pseudo-random sequence for promos to make changes consistent
    let promoSeed = 42;
    function pseudoRandom() {
        let x = Math.sin(promoSeed++) * 10000;
        return x - Math.floor(x);
    }

    for (let t = 0; t < totalDays; t++) {
        const currentDate = new Date(startDate);
        currentDate.setDate(startDate.getDate() + t);
        
        // 1. Base + Trend
        const trend = t * trendFactor;
        
        // 2. Weekly Seasonality (Friday=25, Sat=45, Sun=30, Mon=-15, Tue=-10, Wed=-5, Thu=0)
        let weekly = 0;
        if (useWeekly) {
            const dayOfWeek = currentDate.getDay(); // 0 = Sunday, 1 = Monday, etc.
            const weeklyMap = {
                1: -15.0, // Mon
                2: -10.0, // Tue
                3: -5.0,  // Wed
                4: 0.0,   // Thu
                5: 25.0,  // Fri
                6: 45.0,  // Sat
                0: 30.0   // Sun
            };
            weekly = weeklyMap[dayOfWeek];
        }
        
        // 3. Annual Seasonality (sinusoidal + December spike + July spike)
        let annual = 0;
        if (useAnnual) {
            // Day of year (approx)
            const startOfYear = new Date(currentDate.getFullYear(), 0, 1);
            const dayOfYear = Math.floor((currentDate - startOfYear) / (24 * 60 * 60 * 1000)) + 1;
            
            const generalWave = 25.0 * Math.sin(2 * Math.PI * dayOfYear / 365.0);
            const decPeak = 40.0 * Math.exp(-Math.pow((dayOfYear - 350) / 15.0, 2));
            const julPeak = 20.0 * Math.exp(-Math.pow((dayOfYear - 190) / 10.0, 2));
            
            annual = generalWave + decPeak + julPeak;
        }
        
        // 4. Promo effect (2% chance of large spike)
        let promo = 0;
        if (usePromos) {
            // Use pseudoRandom to make promo days persistent across sliding inputs
            if (pseudoRandom() < 0.02) {
                promo = 60.0 + pseudoRandom() * 60.0;
            }
        }
        
        // 5. Random Noise
        const noise = randomNormal(0, stdDev);
        
        // Calculate Total Sales
        let sales = baseDemand + trend + weekly + annual + promo + noise;
        if (sales < 0) sales = 0;
        
        data.push({
            date: currentDate,
            dateString: currentDate.toISOString().split('T')[0],
            sales: Math.round(sales * 100) / 100,
            components: {
                base: baseDemand,
                trend: Math.round(trend * 100) / 100,
                weekly: Math.round(weekly * 100) / 100,
                annual: Math.round(annual * 100) / 100,
                promo: Math.round(promo * 100) / 100,
                noise: Math.round(noise * 100) / 100
            }
        });
    }
    
    historicalData = data;
    dataStatus.textContent = `Historical Sales Loaded: ${totalDays} Days`;
}

// OLS Matrix Solver (Gaussian Elimination) for Polynomial Regression
function solvePolynomialOLS(xData, yData, degree) {
    const n = xData.length;
    const m = degree + 1;
    
    // Initialize X^T * X and X^T * Y matrices
    const XT_X = Array.from({ length: m }, () => new Array(m).fill(0));
    const XT_Y = new Array(m).fill(0);
    
    // Accumulate elements
    for (let i = 0; i < n; i++) {
        const xVal = xData[i];
        const yVal = yData[i];
        
        // Compute x powers
        const xPowers = new Array(2 * degree + 1).fill(0);
        xPowers[0] = 1.0;
        for (let p = 1; p <= 2 * degree; p++) {
            xPowers[p] = xPowers[p - 1] * xVal;
        }
        
        // Fill XT_X
        for (let row = 0; row < m; row++) {
            for (let col = 0; col < m; col++) {
                XT_X[row][col] += xPowers[row + col];
            }
        }
        
        // Fill XT_Y
        let xPowerY = yVal;
        for (let row = 0; row < m; row++) {
            XT_Y[row] += xPowerY;
            xPowerY *= xVal;
        }
    }
    
    // Gaussian elimination solver
    return gaussianElimination(XT_X, XT_Y);
}

function gaussianElimination(A, b) {
    const n = b.length;
    for (let i = 0; i < n; i++) {
        // Find pivot row
        let maxEl = Math.abs(A[i][i]);
        let maxRow = i;
        for (let k = i + 1; k < n; k++) {
            if (Math.abs(A[k][i]) > maxEl) {
                maxEl = Math.abs(A[k][i]);
                maxRow = k;
            }
        }
        
        // Swap rows
        const tmpA = A[maxRow];
        A[maxRow] = A[i];
        A[i] = tmpA;
        
        const tmpb = b[maxRow];
        b[maxRow] = b[i];
        b[i] = tmpb;
        
        // Check for singularity
        if (Math.abs(A[i][i]) < 1e-12) {
            // singular matrix, regularize diagonal slightly
            A[i][i] += 1e-6;
        }
        
        // Eliminate column elements below pivot
        for (let k = i + 1; k < n; k++) {
            const factor = A[k][i] / A[i][i];
            for (let j = i; j < n; j++) {
                A[k][j] -= factor * A[i][j];
            }
            b[k] -= factor * b[i];
        }
    }
    
    // Back substitution
    const x = new Array(n).fill(0);
    for (let i = n - 1; i >= 0; i--) {
        let sum = b[i];
        for (let j = i + 1; j < n; j++) {
            sum -= A[i][j] * x[j];
        }
        x[i] = sum / A[i][i];
    }
    return x;
}

// Compute metrics: R², MAE, RMSE
function calculateMetrics(actuals, predictions) {
    const n = actuals.length;
    if (n === 0) return { r2: 0, mae: 0, rmse: 0 };
    
    let sumAbsoluteError = 0;
    let sumSquaredError = 0;
    let sumActual = 0;
    
    for (let i = 0; i < n; i++) {
        const diff = actuals[i] - predictions[i];
        sumAbsoluteError += Math.abs(diff);
        sumSquaredError += diff * diff;
        sumActual += actuals[i];
    }
    
    const mae = sumAbsoluteError / n;
    const rmse = Math.sqrt(sumSquaredError / n);
    
    // R-Squared calculation
    const meanActual = sumActual / n;
    let totalSumSquares = 0;
    
    for (let i = 0; i < n; i++) {
        const diff = actuals[i] - meanActual;
        totalSumSquares += diff * diff;
    }
    
    const r2 = totalSumSquares === 0 ? 0.0 : 1.0 - (sumSquaredError / totalSumSquares);
    
    return {
        r2: Math.max(-5.0, Math.round(r2 * 1000) / 1000), // Clip extreme negative R2
        mae: Math.round(mae * 100) / 100,
        rmse: Math.round(rmse * 100) / 100
    };
}

// Forecasting logic
function runModels() {
    const n = historicalData.length;
    const splitPercent = parseInt(trainSplitInput.value) / 100.0;
    const trainSize = Math.round(n * splitPercent);
    const testSize = n - trainSize;
    const horizon = parseInt(forecastHorizonInput.value);
    
    const trainData = historicalData.slice(0, trainSize);
    const testData = historicalData.slice(trainSize);
    
    const trainActual = trainData.map(d => d.sales);
    const testActual = testData.map(d => d.sales);
    
    let trainPred = [];
    let testPred = [];
    let futureFore = [];
    
    const selectedModel = modelSelect.value;
    
    if (selectedModel === 'linear' || selectedModel === 'poly') {
        const degree = selectedModel === 'linear' ? 1 : parseInt(polyDegreeInput.value);
        
        // Generate indices for training
        const xTrain = Array.from({ length: trainSize }, (_, i) => i);
        const yTrain = trainActual;
        
        // Solve coefficients Beta
        const coefficients = solvePolynomialOLS(xTrain, yTrain, degree);
        
        // Predict function
        const predict = (tVal) => {
            let pred = 0;
            let currentPower = 1;
            for (let d = 0; d <= degree; d++) {
                pred += coefficients[d] * currentPower;
                currentPower *= tVal;
            }
            return Math.max(0, pred);
        };
        
        // Evaluate Train
        for (let t = 0; t < trainSize; t++) {
            trainPred.push(predict(t));
        }
        
        // Evaluate Test
        for (let t = trainSize; t < n; t++) {
            testPred.push(predict(t));
        }
        
        // Future out-of-sample forecast
        for (let t = n; t < n + horizon; t++) {
            futureFore.push(predict(t));
        }
        
    } else if (selectedModel === 'sma') {
        const windowSize = parseInt(smaWindowInput.value);
        
        // For SMA, the training prediction is simply the moving average of previous values.
        // For first elements where window is not met, default to sales value or local average.
        for (let t = 0; t < trainSize; t++) {
            if (t < windowSize) {
                const sub = trainActual.slice(0, t + 1);
                trainPred.push(sub.reduce((a,b)=>a+b, 0) / sub.length);
            } else {
                const sub = trainActual.slice(t - windowSize, t);
                trainPred.push(sub.reduce((a,b)=>a+b, 0) / windowSize);
            }
        }
        
        // Test predictions are rolled forward recursively using past window values.
        // We simulate a recursive forecasting window starting at trainSize.
        let historyBuffer = [...trainActual];
        for (let t = 0; t < testSize; t++) {
            const sub = historyBuffer.slice(-windowSize);
            const pred = sub.reduce((a,b)=>a+b, 0) / windowSize;
            testPred.push(pred);
            historyBuffer.push(testActual[t]); // Shift in real actual value (one-step ahead testing)
        }
        
        // Future Forecast is recursively calculated (using forecast outputs as input history)
        let futureBuffer = [...historicalData.map(d => d.sales)];
        for (let t = 0; t < horizon; t++) {
            const sub = futureBuffer.slice(-windowSize);
            const pred = sub.reduce((a,b)=>a+b, 0) / windowSize;
            futureFore.push(pred);
            futureBuffer.push(pred); // Feed prediction back into buffer
        }
        
    } else if (selectedModel === 'holtwinters') {
        const alpha = parseFloat(hwAlphaInput.value);
        const beta = parseFloat(hwBetaInput.value);
        const gamma = parseFloat(hwGammaInput.value);
        const period = 7; // Weekly seasonality
        
        // Holt-Winters Triple Exponential Smoothing (Additive Model)
        
        // 1. Initial level L0, trend T0, seasonals S0..S6
        let L = new Array(trainSize).fill(0);
        let T = new Array(trainSize).fill(0);
        let S = new Array(trainSize).fill(0);
        
        // Initial Level (average of first period)
        let sumFirst = 0;
        for (let i = 0; i < period; i++) sumFirst += trainActual[i];
        const L0 = sumFirst / period;
        
        // Initial Trend
        let sumTrend = 0;
        for (let i = 0; i < period; i++) {
            sumTrend += (trainActual[i + period] - trainActual[i]) / period;
        }
        const T0 = sumTrend / period;
        
        // Initial Seasonals
        for (let i = 0; i < period; i++) {
            S[i] = trainActual[i] - L0;
        }
        
        L[period - 1] = L0;
        T[period - 1] = T0;
        
        // Warmup loop for training data
        // For early indexes we can't forecast properly, just use base actuals
        for (let t = 0; t < period; t++) {
            trainPred.push(trainActual[t]);
        }
        
        for (let t = period; t < trainSize; t++) {
            // Value we smooth
            const Y = trainActual[t];
            
            // Forecast for step t (calculated before updating levels)
            const pred = L[t - 1] + T[t - 1] + S[t - period];
            trainPred.push(Math.max(0, pred));
            
            // Update Level L_t
            L[t] = alpha * (Y - S[t - period]) + (1 - alpha) * (L[t - 1] + T[t - 1]);
            
            // Update Trend T_t
            T[t] = beta * (L[t] - L[t - 1]) + (1 - beta) * T[t - 1];
            
            // Update Seasonal S_t
            S[t] = gamma * (Y - L[t]) + (1 - gamma) * S[t - period];
        }
        
        // Test set evaluation (one-step ahead forecast with updating, or pure forecast?)
        // Standard in stats modeling: we forecast out of sample from training end.
        // Let's perform out-of-sample forecasting for testing to evaluate true test accuracy!
        const lastL = L[trainSize - 1];
        const lastT = T[trainSize - 1];
        
        for (let m = 1; m <= testSize; m++) {
            const seasonalIndex = trainSize - period + ((m - 1) % period);
            const pred = lastL + m * lastT + S[seasonalIndex];
            testPred.push(Math.max(0, pred));
        }
        
        // Future Forecast projection from the end of the historical dataset
        // First we run the HW filtering update through the test set to get final L, T, S values
        let fullL = [...L];
        let fullT = [...T];
        let fullS = [...S];
        
        for (let t = trainSize; t < n; t++) {
            const Y = historicalData[t].sales;
            const predL = alpha * (Y - fullS[t - period]) + (1 - alpha) * (fullL[t - 1] + fullT[t - 1]);
            const predT = beta * (predL - fullL[t - 1]) + (1 - beta) * fullT[t - 1];
            const predS = gamma * (Y - predL) + (1 - gamma) * fullS[t - period];
            
            fullL.push(predL);
            fullT.push(predT);
            fullS.push(predS);
        }
        
        const finalL = fullL[n - 1];
        const finalT = fullT[n - 1];
        
        for (let m = 1; m <= horizon; m++) {
            const seasonalIndex = n - period + ((m - 1) % period);
            const pred = finalL + m * finalT + fullS[seasonalIndex];
            futureFore.push(Math.max(0, pred));
        }
    }
    
    // Evaluate metrics on the Test Set
    const metrics = calculateMetrics(testActual, testPred);
    
    // Calculate Residuals (Actual - Predicted) for test set
    const residuals = [];
    for (let i = 0; i < testSize; i++) {
        residuals.push({
            date: testData[i].date,
            val: testActual[i] - testPred[i]
        });
    }
    
    modelResults = {
        trainPredictions: trainPred,
        testPredictions: testPred,
        futureForecast: futureFore,
        metrics: metrics,
        residuals: residuals
    };
    
    // Render metrics
    updateMetricsUI(metrics);
}

function updateMetricsUI(metrics) {
    metricR2.textContent = metrics.r2;
    metricMAE.textContent = metrics.mae;
    metricRMSE.textContent = metrics.rmse;
    
    // Adjust colors depending on R2 goodness
    const card = document.getElementById('metric-r2-card');
    if (metrics.r2 > 0.7) {
        metricR2.style.color = '#10b981'; // Green (Excellent)
    } else if (metrics.r2 > 0.4) {
        metricR2.style.color = '#f59e0b'; // Amber (Moderate)
    } else {
        metricR2.style.color = '#ec4899'; // Pink/Red (Poor)
    }
}

// Render dynamic charts using Chart.js
function drawCharts() {
    const ctx = document.getElementById('forecastChart').getContext('2d');
    
    // Destroy existing chart to avoid overlay glitching
    if (mainChart) {
        mainChart.destroy();
    }
    
    const splitPercent = parseInt(trainSplitInput.value) / 100.0;
    const trainSize = Math.round(historicalData.length * splitPercent);
    const horizon = parseInt(forecastHorizonInput.value);
    
    if (currentView === 'main') {
        // Series 1: Actual Sales (Train + Test combined)
        const actualLabels = historicalData.map(d => d.dateString);
        const actualSalesData = historicalData.map(d => d.sales);
        
        // Series 2: Train predictions
        const trainPredData = [...modelResults.trainPredictions];
        
        // Series 3: Test predictions
        // Placed at the end of train data
        const testPredData = new Array(trainSize).fill(null).concat(modelResults.testPredictions);
        
        // Series 4: Future Forecast
        // Extend dates into the future
        const lastDate = new Date(historicalData[historicalData.length - 1].date);
        const labels = [...actualLabels];
        const futureDataPoints = new Array(historicalData.length).fill(null);
        
        for (let i = 1; i <= horizon; i++) {
            const futDate = new Date(lastDate);
            futDate.setDate(lastDate.getDate() + i);
            labels.push(futDate.toISOString().split('T')[0]);
            futureDataPoints.push(modelResults.futureForecast[i - 1]);
        }
        
        mainChart = new Chart(ctx, {
            type: 'line',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Historical Actual Sales',
                        data: actualSalesData,
                        borderColor: 'rgba(243, 244, 246, 0.65)',
                        borderWidth: 1.5,
                        pointRadius: 0,
                        fill: false
                    },
                    {
                        label: 'Model Training Fit',
                        data: trainPredData,
                        borderColor: 'rgba(139, 92, 246, 0.4)',
                        borderWidth: 1.5,
                        pointRadius: 0,
                        fill: false,
                        borderDash: [2, 2]
                    },
                    {
                        label: 'Test Set Predictions',
                        data: testPredData,
                        borderColor: '#ec4899',
                        borderWidth: 2,
                        pointRadius: 0,
                        fill: false
                    },
                    {
                        label: 'Future Trend Forecast',
                        data: futureDataPoints,
                        borderColor: '#10b981',
                        borderWidth: 2.5,
                        pointRadius: 2,
                        pointBackgroundColor: '#10b981',
                        fill: false
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'top',
                        labels: {
                            color: '#9ca3af',
                            font: { family: 'Plus Jakarta Sans', size: 11 }
                        }
                    },
                    tooltip: {
                        mode: 'index',
                        intersect: false
                    }
                },
                scales: {
                    x: {
                        grid: { color: 'rgba(255, 255, 255, 0.03)' },
                        ticks: {
                            color: '#6b7280',
                            maxTicksLimit: 12,
                            font: { size: 10 }
                        }
                    },
                    y: {
                        grid: { color: 'rgba(255, 255, 255, 0.03)' },
                        ticks: {
                            color: '#6b7280',
                            font: { size: 10 }
                        },
                        title: {
                            display: true,
                            text: 'Sales Volume (Units)',
                            color: '#9ca3af',
                            font: { family: 'Plus Jakarta Sans', size: 12 }
                        }
                    }
                }
            }
        });
        
    } else {
        // Residuals View (Scatter plot of residuals)
        const residualDates = modelResults.residuals.map(r => r.date.toISOString().split('T')[0]);
        const residualVals = modelResults.residuals.map(r => r.val);
        
        mainChart = new Chart(ctx, {
            type: 'scatter',
            data: {
                datasets: [
                    {
                        label: 'Forecast Residuals (Actual - Predicted)',
                        data: residualVals.map((v, i) => ({ x: i, y: v })),
                        backgroundColor: 'rgba(236, 72, 153, 0.65)',
                        borderColor: 'transparent',
                        pointRadius: 3
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        labels: {
                            color: '#9ca3af',
                            font: { family: 'Plus Jakarta Sans', size: 11 }
                        }
                    }
                },
                scales: {
                    x: {
                        grid: { color: 'rgba(255, 255, 255, 0.03)' },
                        ticks: {
                            color: '#6b7280',
                            callback: function(val) {
                                // Map indexes back to dates
                                const index = Math.round(val);
                                return index >= 0 && index < residualDates.length ? residualDates[index] : '';
                            },
                            maxTicksLimit: 10
                        },
                        title: {
                            display: true,
                            text: 'Test Date',
                            color: '#9ca3af'
                        }
                    },
                    y: {
                        grid: {
                            color: function(context) {
                                if (context.tick.value === 0) return 'rgba(255, 255, 255, 0.3)'; // Bold zero line
                                return 'rgba(255, 255, 255, 0.03)';
                            }
                        },
                        ticks: { color: '#6b7280' },
                        title: {
                            display: true,
                            text: 'Error Margin',
                            color: '#9ca3af'
                        }
                    }
                }
            }
        });
    }
}

// Controller functions & Event Handlers
function toggleModelSettings() {
    const selected = modelSelect.value;
    
    // Hide all
    polySettings.style.display = 'none';
    smaSettings.style.display = 'none';
    hwSettings.style.display = 'none';
    
    // Show specific
    if (selected === 'poly') {
        polySettings.style.display = 'block';
    } else if (selected === 'sma') {
        smaSettings.style.display = 'block';
    } else if (selected === 'holtwinters') {
        hwSettings.style.display = 'block';
    }
}

function updateSliderLabels() {
    // Update numerical readouts
    const trendMap = { 0: 'None', 25: 'Weak', 50: 'Medium', 75: 'Strong', 100: 'Aggressive' };
    const noiseMap = { 0: 'Clean', 20: 'Low', 40: 'Normal', 70: 'High', 100: 'Severe' };
    
    const tVal = parseInt(trendSlopeInput.value);
    const nVal = parseInt(noiseLevelInput.value);
    
    // Helper to get nearest label
    const getLabel = (val, mapping) => {
        const keys = Object.keys(mapping).map(Number);
        const closest = keys.reduce((prev, curr) => Math.abs(curr - val) < Math.abs(prev - val) ? curr : prev);
        return mapping[closest];
    };
    
    trendSlopeVal.textContent = getLabel(tVal, trendMap);
    noiseLevelVal.textContent = getLabel(nVal, noiseMap);
    
    polyDegreeVal.textContent = polyDegreeInput.value;
    smaWindowVal.textContent = `${smaWindowInput.value} Days`;
    trainSplitVal.textContent = `${trainSplitInput.value}% Train`;
    forecastHorizonVal.textContent = `${forecastHorizonInput.value} Days`;
    
    hwAlphaVal.textContent = parseFloat(hwAlphaInput.value).toFixed(2);
    hwBetaVal.textContent = parseFloat(hwBetaInput.value).toFixed(2);
    hwGammaVal.textContent = parseFloat(hwGammaInput.value).toFixed(2);
}

// Add event listeners to trigger live re-calculations
function registerEvents() {
    // Sliders that require re-running models only (instant updates)
    const runTriggers = [
        modelSelect, polyDegreeInput, smaWindowInput, 
        hwAlphaInput, hwBetaInput, hwGammaInput, 
        trainSplitInput, forecastHorizonInput
    ];
    
    runTriggers.forEach(elem => {
        elem.addEventListener('input', () => {
            updateSliderLabels();
            runModels();
            drawCharts();
        });
        elem.addEventListener('change', () => {
            updateSliderLabels();
            runModels();
            drawCharts();
        });
    });
    
    // Model selector specific settings visibility toggle
    modelSelect.addEventListener('change', toggleModelSettings);
    
    // Sliders/checks that change core data require regenerating the dataset
    const dataTriggers = [
        trendSlopeInput, noiseLevelInput, 
        seasonWeeklyCheck, seasonAnnualCheck, promoSpikesCheck
    ];
    
    dataTriggers.forEach(elem => {
        elem.addEventListener('input', updateSliderLabels);
    });
    
    regenerateDataBtn.addEventListener('click', () => {
        generateDataset();
        runModels();
        drawCharts();
    });
    
    // Chart toggle views
    chartBtnMain.addEventListener('click', () => {
        currentView = 'main';
        chartBtnMain.classList.add('active');
        chartBtnResiduals.classList.remove('active');
        drawCharts();
    });
    
    chartBtnResiduals.addEventListener('click', () => {
        currentView = 'residuals';
        chartBtnResiduals.classList.add('active');
        chartBtnMain.classList.remove('active');
        drawCharts();
    });
    
    // Academy tabs navigation
    tabLinks.forEach(tab => {
        tab.addEventListener('click', (e) => {
            tabLinks.forEach(t => t.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));
            
            tab.classList.add('active');
            const tabId = tab.getAttribute('data-tab');
            document.getElementById(tabId).classList.add('active');
        });
    });
}

// App Initialization
function init() {
    updateSliderLabels();
    toggleModelSettings();
    registerEvents();
    
    // Generate base data, run analytics, and render
    generateDataset();
    runModels();
    drawCharts();
}

window.onload = init;
