/**
 * Taxi RL Script - Final Feature Fulfillment
 */

class TaxiEnv {
    constructor() {
        this.rows = 5; this.cols = 5;
        this.locs = [[0, 0], [0, 4], [4, 0], [4, 3]]; // R, G, Y, B
        this.reset();
    }
    encode(tr, tc, pi, di) { return ((tr * 5 + tc) * 5 + pi) * 4 + di; }
    decode(i) {
        const di = i % 4; i = Math.floor(i / 4);
        const pi = i % 5; i = Math.floor(i / 5);
        const tc = i % 5; i = Math.floor(i / 5);
        const tr = i;
        return [tr, tc, pi, di];
    }
    reset() {
        this.taxiRow = Math.floor(Math.random() * 5);
        this.taxiCol = Math.floor(Math.random() * 5);
        this.passIdx = Math.floor(Math.random() * 5);
        this.destIdx = Math.floor(Math.random() * 4);
        while (this.passIdx === this.destIdx) this.passIdx = Math.floor(Math.random() * 4);
        this.steps = 0;
        return this.encode(this.taxiRow, this.taxiCol, this.passIdx, this.destIdx);
    }
    step(action) {
        let reward = -1, done = false;
        let [tr, tc, pi, di] = [this.taxiRow, this.taxiCol, this.passIdx, this.destIdx];
        const moves = [[1,0], [-1,0], [0,1], [0,-1]]; // S, N, E, W
        if (action < 4) {
            const [dr, dc] = moves[action];
            const nr = tr + dr, nc = tc + dc;
            if (nr >= 0 && nr < 5 && nc >= 0 && nc < 5 && !this.hasWall(tr, tc, nr, nc)) { tr = nr; tc = nc; }
        } else if (action === 4) { // Pickup
            if (pi < 4 && tr === this.locs[pi][0] && tc === this.locs[pi][1]) pi = 4;
            else reward = -10;
        } else if (action === 5) { // Dropoff
            if (pi === 4 && tr === this.locs[di][0] && tc === this.locs[di][1]) { reward = 20; done = true; }
            else reward = -10;
        }
        this.taxiRow = tr; this.taxiCol = tc; this.passIdx = pi;
        this.steps++; if (this.steps >= 200) done = true;
        return { state: this.encode(tr, tc, pi, di), reward, done };
    }
    hasWall(r1, c1, r2, c2) {
        if ((r1 === 0 || r1 === 1) && ((c1 === 1 && c2 === 2) || (c1 === 2 && c2 === 1))) return true;
        if ((r1 === 3 || r1 === 4) && ((c1 === 0 && c2 === 1) || (c1 === 1 && c2 === 0))) return true;
        if ((r1 === 3 || r1 === 4) && ((c1 === 2 && c2 === 3) || (c1 === 3 && c2 === 2))) return true;
        return false;
    }
}

class QAgent {
    constructor() {
        this.qTable = Array.from({ length: 500 }, () => new Array(6).fill(0));
        this.lr = 0.1; this.gamma = 0.99; this.epsilon = 1.0;
        this.epsilonMin = 0.01; this.epsilonDecay = 0.995;
    }
    chooseAction(state, training = true) {
        if (training && Math.random() < this.epsilon) return Math.floor(Math.random() * 6);
        const row = this.qTable[state];
        let max = -Infinity, best = 0;
        for (let i = 0; i < 6; i++) if (row[i] > max) { max = row[i]; best = i; }
        return best;
    }
    update(s, a, r, ns, done) {
        const nextMax = done ? 0 : Math.max(...this.qTable[ns]);
        this.qTable[s][a] += this.lr * (r + this.gamma * nextMax - this.qTable[s][a]);
    }
}

// Global State
const env = new TaxiEnv();
const agent = new QAgent();
let currentState = env.reset();
let totalEpisodes = 0;
let rewardHistory = [];
let stepHistory = [];
let isAutoPlaying = false;

// UI Elements
const currentEpEl = document.getElementById('current-ep');
const avgRewardEl = document.getElementById('avg-reward');
const avgStepsEl = document.getElementById('avg-steps');
const epsilonValEl = document.getElementById('epsilon-val');
const epsilonBarEl = document.getElementById('epsilon-bar');
const taxiEl = document.getElementById('taxi');
const passEl = document.getElementById('passenger');
const destEl = document.getElementById('destination');
const logEl = document.getElementById('log');

// Initialize Grid
const gridEl = document.getElementById('grid');
for (let r = 0; r < 5; r++) {
    for (let c = 0; c < 5; c++) {
        const cell = document.createElement('div');
        cell.className = 'cell';
        if ((r === 0 || r === 1) && c === 1) cell.classList.add('wall-right');
        if ((r === 3 || r === 4) && (c === 0 || c === 2)) cell.classList.add('wall-right');
        if (r === 0 && c === 0) cell.classList.add('red');
        if (r === 0 && c === 4) cell.classList.add('green');
        if (r === 4 && c === 0) cell.classList.add('yellow');
        if (r === 4 && c === 3) cell.classList.add('blue');
        gridEl.insertBefore(cell, taxiEl);
    }
}

// Logging System
function log(msg, type = '') {
    const entry = document.createElement('div');
    entry.className = `log-entry ${type}`;
    entry.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
    logEl.prepend(entry);
    if (logEl.children.length > 50) logEl.lastElementChild.remove();
}

// Tab Switching
document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.onclick = () => {
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
        btn.classList.add('active');
        document.getElementById(btn.dataset.tab).classList.add('active');
    };
});

// Hyperparameter Sliders
const sliderLr = document.getElementById('slider-lr');
const sliderGamma = document.getElementById('slider-gamma');
const sliderDecay = document.getElementById('slider-decay');

sliderLr.oninput = (e) => { agent.lr = parseFloat(e.target.value); document.getElementById('val-lr').textContent = agent.lr.toFixed(2); };
sliderGamma.oninput = (e) => { agent.gamma = parseFloat(e.target.value); document.getElementById('val-gamma').textContent = agent.gamma.toFixed(3); };
sliderDecay.oninput = (e) => { agent.epsilonDecay = parseFloat(e.target.value); document.getElementById('val-decay').textContent = agent.epsilonDecay.toFixed(3); };

// Chart.js Setup
const createGradient = (ctx, color) => {
    const gradient = ctx.createLinearGradient(0, 0, 0, 400);
    gradient.addColorStop(0, color.replace('1)', '0.3)'));
    gradient.addColorStop(1, color.replace('1)', '0)'));
    return gradient;
};
function movingAverage(data, windowSize) {
    const result = [];
    for (let i = 0; i < data.length; i++) {
        const start = Math.max(0, i - windowSize + 1);
        const subset = data.slice(start, i + 1);
        result.push(subset.reduce((a, b) => a + b, 0) / subset.length);
    }
    return result;
}
const chartOptions = (title) => ({
    responsive: true, maintainAspectRatio: false, interaction: { intersect: false, mode: 'index' },
    plugins: { legend: { display: true, labels: { color: '#94a3b8' } } },
    scales: { x: { display: true, grid: { display: false }, ticks: { color: '#64748b' } }, y: { display: true, grid: { color: '#1e293b' }, ticks: { color: '#64748b' } } }
});
const rewardChart = new Chart(document.getElementById('chart-rewards').getContext('2d'), {
    type: 'line', data: { labels: [], datasets: [
        { label: 'Raw Reward', data: [], borderColor: 'rgba(59, 130, 246, 0.2)', borderWidth: 1, pointRadius: 0, fill: false },
        { label: 'Smoothed Reward', data: [], borderColor: 'rgba(59, 130, 246, 1)', borderWidth: 3, pointRadius: 0, fill: true, backgroundColor: (c) => createGradient(c.chart.ctx, 'rgba(59, 130, 246, 1)'), tension: 0.4 }
    ]}, options: chartOptions('Rewards')
});
const stepChart = new Chart(document.getElementById('chart-steps').getContext('2d'), {
    type: 'line', data: { labels: [], datasets: [
        { label: 'Raw Steps', data: [], borderColor: 'rgba(34, 197, 94, 0.2)', borderWidth: 1, pointRadius: 0, fill: false },
        { label: 'Smoothed Steps', data: [], borderColor: 'rgba(34, 197, 94, 1)', borderWidth: 3, pointRadius: 0, fill: true, backgroundColor: (c) => createGradient(c.chart.ctx, 'rgba(34, 197, 94, 1)'), tension: 0.4 }
    ]}, options: chartOptions('Steps')
});

function updateCharts() {
    const sampling = Math.max(1, Math.floor(rewardHistory.length / 500));
    const labels = rewardHistory.filter((_, i) => i % sampling === 0).map((_, i) => (i * sampling).toLocaleString());
    const rawR = rewardHistory.filter((_, i) => i % sampling === 0);
    const smoothR = movingAverage(rewardHistory, 100).filter((_, i) => i % sampling === 0);
    const rawS = stepHistory.filter((_, i) => i % sampling === 0);
    const smoothS = movingAverage(stepHistory, 100).filter((_, i) => i % sampling === 0);
    rewardChart.data.labels = labels; rewardChart.data.datasets[0].data = rawR; rewardChart.data.datasets[1].data = smoothR; rewardChart.update('none');
    stepChart.data.labels = labels; stepChart.data.datasets[0].data = rawS; stepChart.data.datasets[1].data = smoothS; stepChart.update('none');
}

function updateUI() {
    const [tr, tc, pi, di] = env.decode(currentState);
    taxiEl.style.transform = `translate(${tc * 71 + 10}px, ${tr * 71 + 10}px)`;
    taxiEl.textContent = pi === 4 ? '🚕' : '🚖';
    if (pi < 4) { passEl.style.display = 'block'; passEl.style.transform = `translate(${env.locs[pi][1] * 71 + 30}px, ${env.locs[pi][0] * 71 + 30}px)`; }
    else passEl.style.display = 'none';
    destEl.style.transform = `translate(${env.locs[di][1] * 71 + 20}px, ${env.locs[di][0] * 71 + 20}px)`;
    currentEpEl.textContent = totalEpisodes.toLocaleString();
    if (rewardHistory.length > 0) {
        const avgR = rewardHistory.slice(-100).reduce((a,b)=>a+b,0) / Math.min(100, rewardHistory.length);
        avgRewardEl.textContent = avgR.toFixed(1);
        const avgS = stepHistory.slice(-100).reduce((a,b)=>a+b,0) / Math.min(100, stepHistory.length);
        avgStepsEl.textContent = Math.round(avgS);
    }
    epsilonValEl.textContent = agent.epsilon.toFixed(3);
    epsilonBarEl.style.width = `${agent.epsilon * 100}%`;
}

async function trainBatch(n = 500) {
    log(`Starting batch of ${n} episodes...`, 'system');
    for (let i = 0; i < n; i++) {
        let s = env.reset(), totalR = 0, steps = 0, done = false;
        while (!done && steps < 200) {
            const a = agent.chooseAction(s, true);
            const res = env.step(a);
            agent.update(s, a, res.reward, res.state, res.done);
            s = res.state; totalR += res.reward; done = res.done; steps++;
        }
        totalEpisodes++; rewardHistory.push(totalR); stepHistory.push(steps);
        agent.epsilon = Math.max(agent.epsilonMin, agent.epsilon * agent.epsilonDecay);
        if (i % 50 === 0) { updateUI(); updateCharts(); await new Promise(r => setTimeout(r, 1)); }
    }
    log(`Batch complete. Total episodes: ${totalEpisodes}`, 'system');
    currentState = env.reset(); updateUI(); updateCharts();
}

document.getElementById('btn-train').onclick = () => trainBatch(1000);
document.getElementById('btn-reset').onclick = () => {
    totalEpisodes = 0; rewardHistory = []; stepHistory = [];
    agent.qTable = Array.from({ length: 500 }, () => new Array(6).fill(0));
    agent.epsilon = 1.0; currentState = env.reset(); updateUI(); updateCharts();
    log("System Reset: All progress and knowledge cleared.", 'system');
};
document.getElementById('btn-auto').onclick = () => {
    isAutoPlaying = !isAutoPlaying;
    const btn = document.getElementById('btn-auto');
    btn.textContent = isAutoPlaying ? 'Pause' : 'Auto-Play';
    if (isAutoPlaying) {
        const loop = () => {
            if (!isAutoPlaying) return;
            const a = agent.chooseAction(currentState, false);
            const res = env.step(a);
            log(`Action: ${a} | Reward: ${res.reward}`, res.reward > 0 ? 'reward-pos' : (res.reward < -1 ? 'reward-neg' : ''));
            currentState = res.state; updateUI();
            if (res.done) { log("Goal reached! Resetting...", 'system'); currentState = env.reset(); }
            setTimeout(loop, 200);
        };
        loop();
    }
};

updateUI();
log("Dashboard ready. Welcome, Antigravity User.", 'system');

// AI Chat Logic
const chatInput = document.getElementById('chat-input');
const chatBtn = document.getElementById('btn-send-chat');
const chatMessages = document.getElementById('chat-messages');

let chatHistory = [];

async function sendChatMessage() {
    const text = chatInput.value.trim();
    if (!text) return;

    // Add user message
    addMessage(text, 'user');
    chatInput.value = '';
    chatHistory.push({ role: 'user', content: text });

    // Add loading indicator
    const loadingId = addLoadingIndicator();

    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ messages: chatHistory })
        });

        const data = await response.json();
        removeLoadingIndicator(loadingId);

        if (data.message) {
            addMessage(data.message, 'ai');
            chatHistory.push({ role: 'assistant', content: data.message });
        } else if (data.error) {
            addMessage("Sorry, I encountered an error: " + data.error, 'ai');
        }
    } catch (err) {
        removeLoadingIndicator(loadingId);
        addMessage("Failed to connect to the AI server. Make sure server.py is running.", 'ai');
        console.error(err);
    }
}

function addMessage(text, role) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${role}`;
    
    // Basic markdown-to-html (bold and code)
    let formattedText = text
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/`(.*?)`/g, '<code>$1</code>')
        .replace(/\n/g, '<br>');
    
    msgDiv.innerHTML = formattedText;
    chatMessages.appendChild(msgDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function addLoadingIndicator() {
    const id = 'loading-' + Date.now();
    const loadDiv = document.createElement('div');
    loadDiv.id = id;
    loadDiv.className = 'message ai loading';
    loadDiv.innerHTML = '<div class="dot-pulse"></div><div class="dot-pulse"></div><div class="dot-pulse"></div>';
    chatMessages.appendChild(loadDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return id;
}

function removeLoadingIndicator(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
}

chatBtn.onclick = sendChatMessage;
chatInput.onkeypress = (e) => { if (e.key === 'Enter') sendChatMessage(); };

// Clear Chat functionality
document.getElementById('btn-clear-chat').onclick = () => {
    chatHistory = [];
    chatMessages.innerHTML = `
        <div class="message ai">
            Chat cleared. How else can I help you with your Taxi RL project?
        </div>
    `;
    log("AI Chat history cleared.", 'system');
};
