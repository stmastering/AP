import { useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { useEditorStore } from '../../../store/useEditorStore';
import { Loader2, ScanFace, Sparkles } from 'lucide-react';

type Preview = {
  previewDataUrl: string;
  maskDataUrl: string;
  faceCount: number;
  width: number;
  height: number;
};

export default function HumanProPanel() {
  const [strength, setStrength] = useState(55);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [showMask, setShowMask] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runRetouch = async () => {
    setBusy(true);
    setError(null);
    try {
      const result = await invoke<Preview>('humanpro_retouch_preview', {
        jsAdjustments: useEditorStore.getState().adjustments,
        strength: strength / 100,
      });
      setPreview(result);
      setShowMask(false);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="mx-3 my-3 rounded-xl border border-border-color bg-surface p-3 space-y-3">
      <div className="flex items-center gap-2">
        <ScanFace size={17} />
        <div className="min-w-0 flex-1">
          <div className="text-sm font-semibold">HumanPro · Ретушь кожи</div>
          <div className="text-xs text-text-secondary">MediaPipe · BiSeNet · ABPN</div>
        </div>
      </div>
      <label className="block text-xs">
        <span className="flex justify-between mb-1">
          <span>Сила ретуши</span><span>{strength}%</span>
        </span>
        <input
          className="w-full accent-accent"
          type="range"
          min="0"
          max="100"
          step="1"
          value={strength}
          disabled={busy}
          onChange={(event) => setStrength(Number(event.currentTarget.value))}
        />
      </label>
      <button
        type="button"
        className="w-full rounded-lg bg-accent px-3 py-2 text-sm font-medium text-white disabled:opacity-50 flex items-center justify-center gap-2"
        disabled={busy}
        onClick={() => void runRetouch()}
      >
        {busy ? <Loader2 size={15} className="animate-spin" /> : <Sparkles size={15} />}
        {busy ? 'Обработка лица…' : 'Создать предпросмотр AP'}
      </button>
      {error && <p className="text-xs text-red-400 break-words">{error}</p>}
      {preview && (
        <div className="space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span>{preview.faceCount} лиц · {preview.width} × {preview.height}</span>
            <button type="button" className="underline" onClick={() => setShowMask((value) => !value)}>
              {showMask ? 'Показать результат' : 'Показать маску'}
            </button>
          </div>
          <img
            className="w-full max-h-64 rounded-lg object-contain bg-black/20"
            src={showMask ? preview.maskDataUrl : preview.previewDataUrl}
            alt={showMask ? 'HumanPro skin mask' : 'HumanPro retouch preview'}
          />
          <p className="text-[11px] leading-4 text-text-secondary">
            Это проверочный предпросмотр. Результат пока не записывается в стек коррекций и экспорт RapidRAW.
          </p>
        </div>
      )}
    </section>
  );
}
