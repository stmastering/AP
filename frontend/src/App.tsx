import { useEffect, useRef, useState, type ReactNode } from "react";
import { invoke } from "@tauri-apps/api/core";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { open } from "@tauri-apps/plugin-dialog";
import {
  Aperture, ChevronDown, ChevronLeft, ChevronRight, Crop, Download,
  FolderOpen, Grid2X2, Image as ImageIcon, Layers3, Minus,
  PanelLeftClose, PanelRightClose, Plus, RotateCcw, Settings2,
  SlidersHorizontal, Sparkles, Star, Sun, WandSparkles, X
} from "lucide-react";

type OpenImageResponse = {
  documentId: number;
  fileName: string;
  width: number;
  height: number;
  format: string;
  previewDataUrl: string;
};
type AppInfo = { name: string; version: string; frontend: string };
type PreviewUpdateResponse = { previewDataUrl: string };

function App() {
  const [info, setInfo] = useState<AppInfo | null>(null);
  const [image, setImage] = useState<OpenImageResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [exposureEv, setExposureEv] = useState(0);
  const previewRequestId = useRef(0);
  const [activePanel, setActivePanel] = useState("Разработка");
  const [libraryOpen, setLibraryOpen] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const appWindow = getCurrentWindow();

  useEffect(() => {
    let cancelled = false;
    const reportError = (reason: unknown) => {
      if (!cancelled) {
        setError(reason instanceof Error ? reason.message : String(reason));
      }
    };
    void invoke("frontend_ready")
      .then(() => invoke<AppInfo>("app_info"))
      .then(async (result) => {
        if (cancelled) return;
        setInfo(result);

        // The packaged-app CI sets these variables; regular launches skip this path.
        const fixturePath = await invoke<string | null>("ui_smoke_fixture_path");
        if (!fixturePath || cancelled) return;
        requestAnimationFrame(async () => {
          try {
            const shell = document.querySelector<HTMLElement>("#root .app-shell");
            const inspector = document.querySelector(".inspector-panel");
            const bounds = shell?.getBoundingClientRect();
            if (!shell || !inspector || !bounds || bounds.width < 900 || bounds.height < 600) {
              throw new Error("React workspace or inspector did not render at the expected size");
            }

            const opened = await invoke<OpenImageResponse>("open_image_path", { path: fixturePath });
            if (cancelled) return;
            setImage(opened);
            const exposureEv = 0.5;
            const rendered = await invoke<PreviewUpdateResponse>("render_image_preview", {
              documentId: opened.documentId,
              exposureEv
            });
            const previewChanged = rendered.previewDataUrl !== opened.previewDataUrl;
            setExposureEv(exposureEv);
            setImage({ ...opened, previewDataUrl: rendered.previewDataUrl });
            requestAnimationFrame(async () => {
              try {
                const preview = document.querySelector<HTMLImageElement>(".photo-preview");
                if (!preview) throw new Error("RAW smoke test did not mount the image preview");
                await preview.decode();
                await invoke("ui_smoke_image_ready", {
                  report: {
                    shell: true,
                    inspector: true,
                    width: bounds.width,
                    height: bounds.height,
                    imageWidth: preview.naturalWidth,
                    imageHeight: preview.naturalHeight,
                    exposureEv,
                    previewChanged
                  }
                });
              } catch (reason) {
                reportError(reason);
              }
            });
          } catch (reason) {
            reportError(reason);
          }
        });
      })
      .catch(reportError);
    return () => {
      cancelled = true;
    };
  }, []);

  const openPhoto = async () => {
    setError(null);
    try {
      const selected = await open({
        multiple: false,
        filters: [{
          name: "Фотографии",
          extensions: [
            "jpg", "jpeg", "png", "tif", "tiff", "bmp", "webp",
            "3fr", "ari", "arw", "cr2", "cr3", "dng", "erf", "fff",
            "iiq", "k25", "kdc", "mef", "mos", "mrw", "nef", "nrw",
            "orf", "pef", "raf", "raw", "rw2", "sr2", "srf", "x3f"
          ]
        }]
      });
      if (typeof selected !== "string") return;

      setBusy(true);
      try {
        const result = await invoke<OpenImageResponse>("open_image_path", { path: selected });
        if (image) {
          await invoke("close_image_document", { documentId: image.documentId }).catch(() => undefined);
        }
        previewRequestId.current += 1;
        setExposureEv(0);
        setImage(result);
      } finally {
        setBusy(false);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    }
  };

  const renderExposure = async (value: number) => {
    if (!image) return;
    const documentId = image.documentId;
    const requestId = ++previewRequestId.current;
    setError(null);
    try {
      const result = await invoke<PreviewUpdateResponse>("render_image_preview", {
        documentId,
        exposureEv: value
      });
      if (requestId !== previewRequestId.current) return;
      setImage((current) => current?.documentId === documentId
        ? { ...current, previewDataUrl: result.previewDataUrl }
        : current);
    } catch (reason) {
      if (requestId === previewRequestId.current) {
        setError(reason instanceof Error ? reason.message : String(reason));
      }
    }
  };

  return (
    <main className="app-shell">
      <header className="titlebar" data-tauri-drag-region>
        <div className="brand"><Aperture size={18} /><span>HumanPro</span><span className="brand-version">PHOTO WORKSPACE</span></div>
        <div className="top-actions">
          <button className="toolbar-button" disabled={busy} onClick={() => void openPhoto()}><FolderOpen size={15} /> Открыть</button>
          <button className="toolbar-button" disabled={!image || exposureEv === 0} onClick={() => {
            setExposureEv(0);
            void renderExposure(0);
          }}><RotateCcw size={15} /> Сброс</button>
          <button className="toolbar-button" disabled={!image}><Download size={15} /> Экспорт</button>
        </div>
        <div className="window-actions">
          <button aria-label="Свернуть" onClick={() => void appWindow.minimize()}><Minus size={14} /></button>
          <button aria-label="Развернуть" onClick={() => void appWindow.toggleMaximize()}><span className="maximize-glyph" /></button>
          <button aria-label="Закрыть" onClick={() => void appWindow.close()}><X size={14} /></button>
        </div>
      </header>

      <div className="workspace">
        {libraryOpen && <aside className="library-panel">
          <div className="panel-heading"><span>Библиотека</span><button title="Скрыть библиотеку" onClick={() => setLibraryOpen(false)}><PanelLeftClose size={15} /></button></div>
          <button className="library-action active"><ImageIcon size={15} /> Все фотографии <span>{image ? 1 : 0}</span></button>
          <button className="library-action"><Star size={15} /> Избранное</button>
          <button className="library-action"><FolderOpen size={15} /> Папки</button>
          <div className="panel-divider" />
          <div className="section-caption">ТЕКУЩАЯ СЕССИЯ</div>
          {image ? <button className="photo-row selected" onClick={() => setError(null)}>
            <img src={image.previewDataUrl} alt="" /><span><b>{image.fileName}</b><small>{image.width} × {image.height}</small></span>
          </button> : <p className="muted small-copy">Откройте фотографию, чтобы начать обработку.</p>}
          <div className="library-footer"><span>HumanPro {info?.version ?? "0.1.0"}</span><button title="Настройки"><Settings2 size={15} /></button></div>
        </aside>}

        <section className="editor-area">
          <div className="editor-toolbar">
            <div className="toolbar-group">
              {!libraryOpen && <button title="Показать библиотеку" onClick={() => setLibraryOpen(true)}><PanelLeftClose size={15} /></button>}
              <button title="Сетка"><Grid2X2 size={15} /></button>
              <button title="Кадрирование" disabled={!image}><Crop size={15} /></button>
              <button title="Слои" disabled={!image}><Layers3 size={15} /></button>
            </div>
            <div className="image-title">{image ? image.fileName : "Нет открытой фотографии"}</div>
            <div className="toolbar-group">
              <button title="Предыдущая"><ChevronLeft size={15} /></button>
              <button title="Следующая"><ChevronRight size={15} /></button>
              {!inspectorOpen && <button title="Показать настройки" onClick={() => setInspectorOpen(true)}><PanelRightClose size={15} /></button>}
            </div>
          </div>
          <div className="canvas">
            {image ? <img className="photo-preview" src={image.previewDataUrl} alt={image.fileName} /> :
              <div className="empty-state">
                <div className="empty-icon"><ImageIcon size={34} /></div>
                <h1>Ваша фотостудия</h1>
                <p>Откройте RAW или обычную фотографию, чтобы начать работу.</p>
                <button className="primary-button" onClick={() => void openPhoto()}><Plus size={16} /> Открыть фотографию</button>
                <span>Поддерживаются JPEG, PNG, TIFF, WebP и RAW, включая Nikon NEF</span>
              </div>}
            {busy && <div className="loading-overlay"><div className="spinner" /> Декодирование изображения…</div>}
            {error && <div className="error-toast">{error}<button onClick={() => setError(null)}><X size={13} /></button></div>}
          </div>
          <div className="filmstrip">
            <div className="filmstrip-heading"><span>ПЛЁНКА</span><span>{image ? "1 фото" : "0 фото"}</span></div>
            {image ? <button className="filmstrip-thumb selected" title={image.fileName}><img src={image.previewDataUrl} alt="" /></button> : <div className="filmstrip-empty">Добавленные фотографии появятся здесь</div>}
          </div>
        </section>

        {inspectorOpen && <aside className="inspector-panel">
          <div className="panel-heading"><span>Инспектор</span><button title="Скрыть панель" onClick={() => setInspectorOpen(false)}><PanelRightClose size={15} /></button></div>
          <div className="inspector-tabs">
            {["Разработка", "Маски", "AI", "История"].map((tab) =>
              <button key={tab} className={activePanel === tab ? "selected" : ""} onClick={() => setActivePanel(tab)}>{tab}</button>
            )}
          </div>
          {activePanel === "Разработка" && <div className="inspector-content">
            <div className="section-caption">ОСНОВНЫЕ НАСТРОЙКИ</div>
            <ExposureControl
              value={exposureEv}
              disabled={!image || busy}
              onChange={setExposureEv}
              onCommit={(value) => {
                setExposureEv(value);
                void renderExposure(value);
              }}
            />
            <AdjustmentGroup title="Свет" icon={<Sun size={15} />} rows={["Контраст", "Света", "Тени", "Белые", "Чёрные"]} />
            <AdjustmentGroup title="Цвет" icon={<Sparkles size={15} />} rows={["Температура", "Оттенок", "Красочность", "Насыщенность"]} />
            <AdjustmentGroup title="Детали" icon={<WandSparkles size={15} />} rows={["Текстура", "Чёткость", "Удаление дымки"]} />
            <AdjustmentGroup title="Кривые" icon={<SlidersHorizontal size={15} />} rows={["RGB", "Красный", "Зелёный", "Синий"]} />
            <div className="backend-note">Экспозиция уже применяется в линейном свете на Rust. Исходный документ остаётся неизменным; остальные регуляторы подключаются поэтапно.</div>
          </div>}
          {activePanel === "Маски" && <div className="placeholder-panel"><Layers3 size={24} /><b>Маски и локальные коррекции</b><span>Интеграция с HumanPro backend — следующий этап.</span></div>}
          {activePanel === "AI" && <div className="placeholder-panel"><WandSparkles size={24} /><b>AI-инструменты HumanPro</b><span>Сегментация, ретушь кожи и восстановление текстуры будут подключены к этой панели.</span></div>}
          {activePanel === "История" && <div className="placeholder-panel"><RotateCcw size={24} /><b>История изменений</b><span>Состояние истории будет предоставляться Rust backend.</span></div>}
          <div className="inspector-footer"><span><span className="status-dot" /> Rust engine</span><span>UI migration</span></div>
        </aside>}
      </div>
    </main>
  );
}


function ExposureControl({
  value,
  disabled,
  onChange,
  onCommit
}: {
  value: number;
  disabled: boolean;
  onChange: (value: number) => void;
  onCommit: (value: number) => void;
}) {
  const formatted = (value > 0 ? "+" : "") + value.toFixed(1) + " EV";
  return <section className="exposure-control">
    <div className="exposure-heading">
      <label htmlFor="exposure-ev">Экспозиция</label>
      <span>{formatted}</span>
    </div>
    <input
      id="exposure-ev"
      className="exposure-slider"
      type="range"
      min={-5}
      max={5}
      step={0.1}
      value={value}
      disabled={disabled}
      onChange={(event) => onChange(Number(event.currentTarget.value))}
      onPointerUp={(event) => onCommit(Number(event.currentTarget.value))}
      onKeyUp={(event) => onCommit(Number(event.currentTarget.value))}
    />
    <div className="exposure-scale"><span>−5 EV</span><span>0</span><span>+5 EV</span></div>
  </section>;
}

function AdjustmentGroup({ title, icon, rows }: { title: string; icon: ReactNode; rows: string[] }) {
  const [expanded, setExpanded] = useState(true);
  return <section className="adjustment-group">
    <button className="adjustment-heading" onClick={() => setExpanded(!expanded)}>
      {icon}<b>{title}</b><span>{expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}</span>
    </button>
    {expanded && <div className="adjustment-placeholder">{rows.map((row) =>
      <div className="adjustment-row" key={row}><span>{row}</span><span className="value-placeholder">—</span></div>
    )}</div>}
  </section>;
}
export default App;
