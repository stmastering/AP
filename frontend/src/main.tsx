import React from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./styles.css";

type BoundaryState = { error: Error | null };

class StartupErrorBoundary extends React.Component<
  React.PropsWithChildren,
  BoundaryState
> {
  state: BoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): BoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error("HumanPro frontend failed to render", error, info.componentStack);
  }

  render() {
    if (this.state.error) {
      return (
        <main style={{
          minHeight: "100vh",
          padding: "48px",
          background: "#17191d",
          color: "#e5e7eb",
          fontFamily: "Segoe UI, sans-serif"
        }}>
          <h1>Не удалось открыть интерфейс HumanPro</h1>
          <p>Ошибка React при запуске. Текст ошибки:</p>
          <pre style={{ whiteSpace: "pre-wrap", color: "#ffb4b4" }}>
            {this.state.error.message}
          </pre>
          <p>Отправьте этот текст вместе с версией Windows для диагностики.</p>
        </main>
      );
    }
    return this.props.children;
  }
}

const rootElement = document.getElementById("root");
if (!rootElement) {
  throw new Error("Не найден корневой элемент #root для интерфейса HumanPro.");
}

createRoot(rootElement).render(
  <React.StrictMode>
    <StartupErrorBoundary>
      <App />
    </StartupErrorBoundary>
  </React.StrictMode>
);
