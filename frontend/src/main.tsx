import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

function App() {
  return <main className="shell">
    <header><h1>TestFixer</h1><span className="status">安全模式 · dry-run</span></header>
    <section className="workspace">
      <div><label>仓库路径<input placeholder="D:\\项目\\demo_repo" /></label><label>测试命令<input defaultValue="pytest tests -q" /></label><button>开始诊断</button></div>
      <aside><h2>运行状态</h2><p>等待创建运行</p><p>目标测试：未选择</p><p>基线回归：未执行</p></aside>
    </section>
  </main>;
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
