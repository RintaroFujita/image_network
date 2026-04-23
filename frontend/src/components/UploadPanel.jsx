import { useRef, useCallback, useState } from "react"
import { API_BASE } from "../config"

export function UploadPanel({ images, uploading, onUpload, onDelete }) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)

  const handleDrop = useCallback((e) => {
    e.preventDefault()
    setDragging(false)
    const files = Array.from(e.dataTransfer.files).filter(f => f.type.startsWith("image/"))
    if (files.length > 0) onUpload(files)
  }, [onUpload])

  const handleChange = useCallback((e) => {
    const files = Array.from(e.target.files)
    if (files.length > 0) {
      onUpload(files)
      e.target.value = ""
    }
  }, [onUpload])

  return (
    <div className="panel">
      <div className="panel-header">
        画像一覧 ({images.length})
      </div>

      <div
        className={`dropzone ${dragging ? "dragging" : ""} ${uploading ? "disabled" : ""}`}
        onDrop={handleDrop}
        onDragOver={e => { e.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onClick={() => !uploading && inputRef.current?.click()}
      >
        {uploading ? "アップロード中..." : "ここに画像をドロップ\nまたはクリックして選択"}
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          multiple
          style={{ display: "none" }}
          onChange={handleChange}
        />
      </div>

      <div className="panel-list">
        {images.length === 0 && (
          <p className="panel-empty">まだ画像がありません</p>
        )}
        {images.map(filename => (
          <div key={filename} className="panel-item">
            <img
              src={`${API_BASE}/uploads/${encodeURIComponent(filename)}`}
              alt={filename}
              className="panel-thumb"
            />
            <span className="panel-name" title={filename}>{filename}</span>
            <button
              className="panel-delete"
              onClick={() => onDelete(filename)}
              title="削除"
            >
              ×
            </button>
          </div>
        ))}
      </div>
    </div>
  )
}
