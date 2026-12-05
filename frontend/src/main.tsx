import React, { useState, useEffect, useRef } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';
import { AnswerMarkdown } from './AnswerMarkdown';

type SourceGap = string | { block_id?: string; image_number?: number; review_status?: string; warnings?: string[] };
type Source = { citation_id: string; title: string; section: string; text: string; source_url: string; chunk_id: string; source_information_gaps?: SourceGap[]; source_interpretation_notes?: string[]; locator?: { block_id?: string; image_number?: number; edge_index?: number; table_row?: number } };
type Answer = { status: string; answer: string; sources: Source[]; development_only?: boolean; strategy?: string; retrieval_rounds?: number; llm_calls?: number; memory_used?: boolean; effective_question?: string; stop_reason?: string; workflow_engine?: string; completion_status?: string; task_results?: {task: string; label: string; status: string; order_id?: string}[]; case_facts?: {order_id: string; product: string; installed: boolean; demo_only: boolean}[]; workflow_trace?: string[]; demo_tools?: boolean; context_compression?: { before_chars: number; after_chars: number; stages: string[] }; long_term_memory?: { enabled: boolean; matched: boolean }; trace?: { round: number; query: string; new_evidence_count?: number }[] };
type Turn = { question: string; result?: Answer; error?: string };

// 功能：展示来源文档的解析核对记录，保留图片定位，并与官方条款正文分开。
function SourceNotes({ source }: { source: Source }) {
  const notes = (source.source_information_gaps ?? []).flatMap(gap => {
    if (typeof gap === 'string') return [{ text: gap, location: '来源文档（未提供具体位置）' }];
    const location = [gap.image_number ? `图片 ${gap.image_number}` : '', gap.block_id ?? ''].filter(Boolean).join(' · ') || '来源文档';
    return (gap.warnings ?? []).map(text => ({ text, location }));
  });
  notes.push(...(source.source_interpretation_notes ?? []).map(text => ({ text, location: '图示说明（不作为资料缺失）' })));
  if (!notes.length) return null;
  const unique = notes.filter((note, index) => notes.findIndex(other => other.text === note.text && other.location === note.location) === index);
  return <section className="source-notes" aria-label="来源完整性与解析核对说明"><strong>来源完整性与解析核对说明</strong><p>以下是解析核对记录，并非官方政策条款；材料人工校对完成不代表其中的信息缺口已消失。它们可能涉及同一文档的其他图片，不一定影响当前引用。</p><ul>{unique.map((note, index) => <li key={index}><small>{note.location}</small><span>{note.text}</span></li>)}</ul></section>;
}

// 功能：提供范围与策略选择、短期对话记忆和可展开的原文证据展示。
function App() {
  const [question, setQuestion] = useState('');
  const [seller, setSeller] = useState(() => localStorage.getItem('scope-rag-seller') === 'third_party' ? 'third_party' : 'self_operated');
  const [category, setCategory] = useState(() => { const saved = localStorage.getItem('scope-rag-category'); return saved && ['automotive', 'computer', 'mobile_digital', 'home_furniture', 'software_office'].includes(saved) ? saved : 'automotive'; });
  const [candidates, setCandidates] = useState(false);
  const [strategy, setStrategy] = useState('auto');
  const [workflow, setWorkflow] = useState('langgraph');
  const [skill, setSkill] = useState('auto');
  const [skills, setSkills] = useState<{name: string; description: string}[]>([]);
  useEffect(() => { fetch('/api/v1/skills').then(r => r.json()).then(d => setSkills(d.skills ?? [])).catch(() => {}); }, []);
  const [toolBackend, setToolBackend] = useState('local');
  const [longMemory, setLongMemory] = useState(false);
  const sessionRef = useRef<string | null>(null);
  const scopeInitialized = useRef(false);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const [service, setService] = useState('正在检查服务');
  // 功能：新建问答及改变范围会清除服务端历史，避免跨品类串用上下文。
  function resetConversation() {
    const previous = sessionRef.current;
    sessionRef.current = null;
    localStorage.removeItem('scope-rag-session');
    localStorage.removeItem('scope-rag-seller');
    localStorage.removeItem('scope-rag-category');
    setTurns([]);
    if (previous) fetch(`/api/v1/sessions/${previous}`, { method: 'DELETE' }).catch(() => {});
  }
  useEffect(() => { if (scopeInitialized.current) resetConversation(); else scopeInitialized.current = true; }, [seller, category, candidates]);

  // 功能：显示本机依赖预检结果，不把密钥已配置误认为外部模型一定可用。
  useEffect(() => {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 15000);
    fetch('/api/v1/ready', { signal: controller.signal }).then(async response => {
      const data = await response.json();
      setService(data.ready ? '本机依赖预检通过' : '依赖尚未就绪，可查看服务状态');
    }).catch(() => setService('无法连接服务或检查超时'))
      .finally(() => window.clearTimeout(timeout));
    return () => { controller.abort(); window.clearTimeout(timeout); };
  }, []);

  // 功能：请求本机后端；服务失败时显示错误，不伪造模型答案。
  async function send(event: React.FormEvent) {
    event.preventDefault();
    if (busy || !question.trim()) return;
    const current = question.trim();
    setBusy(true); setQuestion('');
    setTurns(previous => [...previous, { question: current }]);
    try {
      const response = await fetch('/api/v1/ask', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: current, seller_type: seller, category, allow_candidates: candidates, strategy, workflow, skill, tool_backend: toolBackend, long_term_memory: longMemory, session_id: sessionRef.current }) });
      const raw = await response.text();
      if (!raw.trim()) throw new Error('后端未返回数据，请确认问答服务已启动，然后重试。');
      let data;
      try { data = JSON.parse(raw); }
      catch { throw new Error(`问答服务返回异常（HTTP ${response.status}），请检查后端是否启动，并通过 http://127.0.0.1:8002/ 访问页面。`); }
      if (!response.ok) throw new Error((typeof data.detail === 'string' ? data.detail : '请求未通过校验') + (data.request_id ? `（请求编号：${data.request_id}）` : ''));
      if (!data || typeof data.answer !== 'string' || !Array.isArray(data.sources)) throw new Error('问答服务返回格式异常，请稍后重试。');
      if (typeof data.session_id === 'string') { sessionRef.current = data.session_id; if (longMemory) { localStorage.setItem('scope-rag-session', data.session_id); localStorage.setItem('scope-rag-seller', seller); localStorage.setItem('scope-rag-category', category); } }
      setTurns(previous => [...previous.slice(0, -1), { question: current, result: data }]);
    } catch (error) {
      setTurns(previous => [...previous.slice(0, -1), { question: current, error: error instanceof Error ? error.message : '服务暂不可用' }]);
    } finally { setBusy(false); }
  }

  return <div className="shell"><aside><div className="brand">S<span>Scope-RAG</span></div><p className="eyebrow">POLICY KNOWLEDGE</p><h2>把售后问题<br/>问清楚。</h2><p>从政策原文找到依据，让每个回答都有出处。</p><button className="new" disabled={busy} onClick={resetConversation}>＋ 新建问答</button><div className="scope"><h3>本次检索范围</h3><label>商家类型<select disabled={busy} value={seller} onChange={e => { setSeller(e.target.value); if (e.target.value === 'self_operated' && category === 'software_office') setCategory('computer'); }}><option value="self_operated">京东自营</option><option value="third_party">第三方商家</option></select></label><label>商品品类<select disabled={busy} value={category} onChange={e => setCategory(e.target.value)}>{[['automotive','汽车用品'],['computer','电脑'],['mobile_digital','手机数码'],['home_furniture','家居家具'],['software_office','软件/电脑办公（三方）']].map(([v,t]) => <option key={v} value={v} disabled={v === 'software_office' && seller !== 'third_party'}>{t}</option>)}</select></label><label>回答方式<select disabled={busy} value={strategy} onChange={e => setStrategy(e.target.value)}><option value="auto">自动选择</option><option value="single">单轮检索</option><option value="multi">多轮检索（最多3轮）</option></select></label><label>执行流程<select disabled={busy} value={workflow} onChange={e => setWorkflow(e.target.value)}><option value="langgraph">LangGraph 问答与模拟工具</option><option value="adaptive">仅政策问答</option></select></label><label>业务能力<select disabled={busy} value={skill} onChange={e => setSkill(e.target.value)}><option value="auto">自动选择可用 Skill</option>{skills.map(s => <option key={s.name} value={s.name}>{s.description}</option>)}</select></label><label>模拟工具连接<select disabled={busy || workflow !== 'langgraph'} value={toolBackend} onChange={e => setToolBackend(e.target.value)}><option value="local">本地 Function Calling</option><option value="mcp">MCP stdio 服务</option></select></label><label className="check"><input type="checkbox" disabled={busy} checked={longMemory} onChange={e => { setLongMemory(e.target.checked); if (e.target.checked) { sessionRef.current = localStorage.getItem('scope-rag-session'); } else { resetConversation(); } }}/>保存本机会话记忆（30天，可清除）</label><label className="check"><input type="checkbox" disabled={busy} checked={candidates} onChange={e => setCandidates(e.target.checked)}/>使用待审核材料（开发验证）</label><small>人工审核已完成。默认仅检索满足准入条件的本地快照，冲突和范围不明内容仍隔离。</small></div><footer>Scope-RAG / 电商售后知识问答</footer></aside><main><header><span>售后政策助手</span><span className="badge">{service}</span></header><section className="conversation" aria-live="polite">{!turns.length && <div className="welcome"><span className="eyebrow">ASK WITH EVIDENCE</span><h1>售后规则，<br/>有据可循。</h1><p>选择商家与品类，再描述你的问题。</p><div className="suggestions">{['京东自营轮胎安装后还能无理由退货吗？','发货到店商品可以免费保管多久？'].map(text => <button key={text} onClick={() => setQuestion(text)}>{text}<span>↗</span></button>)}</div></div>}{turns.map((turn,i) => <article key={i}><div className="question">{turn.question}</div><div className="answer"><strong>Scope-RAG</strong>{turn.result ? <><div className="state">{turn.result.completion_status === 'partial' ? '部分完成，仍有事项未确认' : turn.result.strategy === 'direct' ? '直接交流' : turn.result.strategy === 'tools' ? '模拟工具结果' : turn.result.status === 'answered' ? '已找到回答依据' : turn.result.status === 'needs_clarification' ? '需要补充条件' : '现有证据不足'}</div><div className="path-info">{turn.result.strategy === 'direct' ? '无需查询政策' : turn.result.strategy === 'tools' ? 'LangGraph 工具流程' : `${turn.result.strategy === 'multi' ? '多轮检索' : turn.result.strategy === 'clarify' ? '追问确认' : '单轮检索'} · ${turn.result.retrieval_rounds ?? 0}轮检索`}{turn.result.memory_used ? ' · 已结合本次对话理解追问' : ''}</div><AnswerMarkdown text={turn.result.answer}/>{!!turn.result.task_results?.length && <details className="retrieval-trace"><summary>查看各项任务完成情况</summary><ul>{turn.result.task_results.map((task, index) => <li key={index}>{task.label}{task.order_id ? ` ${task.order_id}` : ''}：{task.status === 'completed' ? '已完成' : task.status === 'needs_clarification' ? '需要确认条件' : '未完成'}</li>)}</ul></details>}{!!turn.result.case_facts?.length && <details className="retrieval-trace"><summary>本次核验的模拟订单事实</summary>{turn.result.case_facts.map(fact => <p key={fact.order_id}>{fact.order_id} · {fact.product} · {fact.installed ? '已安装' : '未安装'}。这是模拟业务事实，政策结论仍以引用条款为依据。</p>)}</details>}{turn.result.demo_tools && <div className="notice">以下业务结果来自模拟订单，未访问真实订单，未提交退款。</div>}{turn.result.workflow_trace && <details className="retrieval-trace"><summary>查看工作流与记忆</summary><p>{turn.result.workflow_trace.join(' → ')}</p><p>长期记忆：{turn.result.long_term_memory?.enabled ? (turn.result.long_term_memory.matched ? '已读取' : '已开启') : '未开启'}</p>{turn.result.context_compression && <p>历史上下文 {turn.result.context_compression.before_chars} → {turn.result.context_compression.after_chars} 字符（抽取式，非精确模型token数）</p>}</details>}{turn.result.memory_used && turn.result.effective_question && <details className="retrieval-trace"><summary>本次理解的问题</summary><p>{turn.result.effective_question}</p></details>}{!!turn.result.trace?.length && <details className="retrieval-trace"><summary>查看检索过程</summary><ol>{turn.result.trace.map(step => <li key={step.round}>第{step.round}轮：{step.query}{step.new_evidence_count !== undefined ? `（新增${step.new_evidence_count}条候选）` : ''}</li>)}</ol><small>模型调用{turn.result.llm_calls ?? 0}次，含追问消歧、证据评估与回答。检索充分性评估不等于事实正确性验证。</small></details>}{turn.result.development_only && <div className="notice">开发验证：使用了待审核材料，政策有效性仍需核实。</div>}{turn.result.strategy !== 'direct' && turn.result.strategy !== 'tools' && <div className="notice">回答基于本地政策快照，政策当前有效性仍需核实。</div>}<div className="sources">{turn.result.sources?.map(source => <details key={source.citation_id}><summary>[{source.citation_id}] {source.title}<small>{source.section}</small></summary><strong className="evidence-label">政策原文或图片解析片段</strong><p>{source.text}</p><SourceNotes source={source}/><code>{source.chunk_id}</code>{/^https:\/\/help\.jd\.com\//.test(source.source_url) && <a href={source.source_url} target="_blank" rel="noreferrer">查看官方原文 ↗</a>}</details>)}</div></> : turn.error ? <p role="alert" className="error">{turn.error}</p> : <p className="loading">正在检索政策、核对证据并生成回答…</p>}</div></article>)}</section><form onSubmit={send}><label htmlFor="question">你的售后问题</label><div className="composer"><textarea id="question" maxLength={2000} value={question} disabled={busy} onChange={e => setQuestion(e.target.value)} placeholder="例如：轮胎安装后，还能申请无理由退货吗？"/><button disabled={busy || !question.trim()}>{busy ? '处理中…' : '发送 ↗'}</button></div><small>支持结合当前对话理解追问；政策依据每次重新检索。更换范围或新建问答会清除上下文。请勿输入订单隐私信息。</small></form></main></div>;
}

createRoot(document.getElementById('root')!).render(<App/>);
