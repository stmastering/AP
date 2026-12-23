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
  const [tone, setTone] = useState({ contrast: 0, highlights: 0, shadows: 0, whites: 0, blacks: 0 });
  const previewRequestId = useRef(0);
  const [activePanel, setActivePanel] = useState("Разработка");
  const [libraryOpen, setLibraryOpen] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const appWindow = getCurrentWindow();

  useEffect(() => {
    void invoke<AppInfo>("app_info").then(setInfo).catch(() => undefined);
    // Measure the actual mounted workspace before asking Rust to reveal the
    // window. The CI smoke test receives the same validated DOM report.
    requestAnimationFrame(() => {
      const shell = document.querySelector<HTMLElement>("#root .app-shell");
      const inspector = document.querySelector(".inspector-panel");
      const heading = document.querySelector(".empty-state h1")?.textContent ?? "";
      const rootText = document.querySelector("#root")?.textContent ?? "";
      const bounds = shell?.getBoundingClientRect();
      void invoke("frontend_ready", {
        report: {
          shell: Boolean(shell),
          inspector: Boolean(inspector),
          heading,
          rootText,
          width: bounds?.width ?? 0,
          height: bounds?.height ?? 0
        }
      }).then(async () => {
        // In CI only, exercise the exact image-open and exposure IPC used by
        // the visible controls. Normal app launches receive no fixture path.
        const fixturePath = await invoke<string | null>("ui_smoke_fixture_path");
        if (!fixturePath) return;
        const opened = await invoke<OpenImageResponse>("open_image_path", { path: fixturePath });
        setImage(opened);
        const exposureEv = 0.5;
        const rendered = await invoke<PreviewUpdateResponse>("render_tone_preview", {
          documentId: opened.documentId,
          adjustments: {
            exposureEv,
            contrast: 0,
            highlights: 0,
            shadows: 0,
            whites: 0,
            blacks: 0
          }
        });
        const previewChanged = rendered.previewDataUrl !== opened.previewDataUrl;
        setExposureEv(exposureEv);
        setImage({ ...opened, previewDataUrl: rendered.previewDataUrl });
        requestAnimationFrame(() => {
          const preview = document.querySelector<HTMLImageElement>(".photo-preview");
          if (!preview) {
            setError("RAW smoke test did not mount the image preview");
            return;
          }
          void preview.decode().then(() => invoke("ui_smoke_image_ready", {
            width: preview.naturalWidth,
            height: preview.naturalHeight,
            exposureEv,
            previewChanged
          })).catch((reason) => {
            setError(reason instanceof Error ? reason.message : String(reason));
          });
        });
      }).catch((reason) => {
        setError(reason instanceof Error ? reason.message : String(reason));
      });
    });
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
        setTone({ contrast: 0, highlights: 0, shadows: 0, whites: 0, blacks: 0 });
        setImage(result);
      } finally {
        setBusy(false);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    }
  };

  const renderDevelop = async (exposure: number, adjustments: typeof tone) => {
    if (!image) return;
    const documentId = image.documentId;
    const requestId = ++previewRequestId.current;
    setError(null);
    try {
      const result = await invoke<PreviewUpdateResponse>("render_tone_preview", {
        documentId,
        adjustments: { exposureEv: exposure, ...adjustments }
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

  const renderExposure = (value: number) => renderDevelop(value, tone);
  const commitTone = (key: keyof typeof tone, value: number) => {
    const next = { ...tone, [key]: value };
    setTone(next);
    void renderDevelop(exposureEv, next);
  };

  return (
    <main className="app-shell">
      <header className="titlebar" data-tauri-drag-region>
        <div className="brand"><Aperture size={18} /><span>HumanPro</span><span className="brand-version">PHOTO WORKSPACE</span></div>
        <div className="top-actions">
          <button className="toolbar-button" disabled={busy} onClick={() => void openPhoto()}><FolderOpen size={15} /> Открыть</button>
          <button className="toolbar-button" disabled={!image || exposureEv === 0} onClick={() => {
            setExposureEv(0);
            const neutralTone = { contrast: 0, highlights: 0, shadows: 0, whites: 0, blacks: 0 };
            setTone(neutralTone);
            void renderDevelop(0, neutralTone);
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
            <ToneAdjustmentGroup
              title="Свет"
              icon={<Sun size={15} />}
              disabled={!image || busy}
              values={tone}
              onChange={(key, value) => setTone((current) => ({ ...current, [key]: value }))}
              onCommit={commitTone}
            />
            <AdjustmentGroup title="Цвет" icon={<Sparkles size={15} />} rows={["Температура", "Оттенок", "Красочность", "Насыщенность"]} />
            <AdjustmentGroup title="Детали" icon={<WandSparkles size={15} />} rows={["Текстура", "Чёткость", "Удаление дымки"]} />
            <AdjustmentGroup title="Кривые" icon={<SlidersHorizontal size={15} />} rows={["RGB", "Красный", "Зелёный", "Синий"]} />
            <div className="backend-note">Экспозиция и тоновые регуляторы работают в линейном свете на Rust. Исходный документ остаётся неизменным; цвет и детализация подключаются следующими этапами.</div>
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

type ToneKey = "contrast" | "highlights" | "shadows" | "whites" | "blacks";
const toneRows: { key: ToneKey; label: string }[] = [
  { key: "contrast", label: "Контраст" },
  { key: "highlights", label: "Света" },
  { key: "shadows", label: "Тени" },
  { key: "whites", label: "Белые" },
  { key: "blacks", label: "Чёрные" }
];

function ToneAdjustmentGroup({
  title, icon, disabled, values, onChange, onCommit
}: {
  title: string;
  icon: ReactNode;
  disabled: boolean;
  values: Record<ToneKey, number>;
  onChange: (key: ToneKey, value: number) => void;
  onCommit: (key: ToneKey, value: number) => void;
}) {
  const [expanded, setExpanded] = useState(true);
  return <section className="adjustment-group">
    <button className="adjustment-heading" onClick={() => setExpanded(!expanded)}>
      {icon}<b>{title}</b><span>{expanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}</span>
    </button>
    {expanded && <div className="tone-adjustments">
      {toneRows.map(({ key, label }) => <div className="tone-row" key={key}>
        <div className="tone-row-heading"><label htmlFor={`tone-${key}`}>{label}</label><span>{values[key] > 0 ? "+" : ""}{values[key]}</span></div>
        <input
          id={`tone-${key}`}
          type="range"
          min={-100}
          max={100}
          step={1}
          value={values[key]}
          disabled={disabled}
          onChange={(event) => onChange(key, Number(event.currentTarget.value))}
          onPointerUp={(event) => onCommit(key, Number(event.currentTarget.value))}
          onKeyUp={(event) => onCommit(key, Number(event.currentTarget.value))}
        />
      </div>)}
    </div>}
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
