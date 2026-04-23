import { useState, useEffect, useCallback } from "react"
import { ImageMap } from "./components/ImageMap"
import { UploadPanel } from "./components/UploadPanel"
import axios from "axios"
import { API_BASE } from "./config"
import "./App.css"

export default function App() {
  const [points, setPoints] = useState([])
  const [clusters, setClusters] = useState([])
  const [images, setImages] = useState([])
  const [loading, setLoading] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [panelOpen, setPanelOpen] = useState(false)
  const [error, setError] = useState(null)

  const fetchMap = useCallback(async () => {
    const res = await axios.get(`${API_BASE}/api/map`)
    setPoints(res.data.points)
    setClusters(res.data.clusters)
  }, [])

  const fetchImages = useCallback(async () => {
    try {
      const res = await axios.get(`${API_BASE}/api/images`)
      setImages(res.data.images)
    } catch {
      setError("画像一覧の取得に失敗しました")
    }
  }, [])

  useEffect(() => {
    fetchImages()
    setLoading(true)
    fetchMap().catch(() => setError("マップの取得に失敗しました")).finally(() => setLoading(false))
  }, [fetchImages, fetchMap])

  const handleUpload = useCallback(async (files) => {
    try {
      setUploading(true)
      const formData = new FormData()
      files.forEach(f => formData.append("files", f))
      await axios.post(`${API_BASE}/api/images`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      })
      await fetchImages()
      setLoading(true)
      await fetchMap().finally(() => setLoading(false))
    } catch {
      setError("アップロードに失敗しました")
    } finally {
      setUploading(false)
    }
  }, [fetchImages, fetchMap])

  const handleDelete = useCallback(async (filename) => {
    try {
      await axios.delete(`${API_BASE}/api/images/${encodeURIComponent(filename)}`)
      await fetchImages()
      setLoading(true)
      await fetchMap().finally(() => setLoading(false))
    } catch {
      setError("削除に失敗しました")
    }
  }, [fetchImages, fetchMap])

  return (
    <div className="app">
      <header className="header">
        <h1 className="title">Image Network</h1>
        <div className="header-right">
          {(loading || uploading) && (
            <span className="status-text">
              {uploading ? "アップロード中..." : "マップ計算中..."}
            </span>
          )}
          <span className="count">{images.length} images</span>
          <button className="btn-primary" onClick={() => setPanelOpen(o => !o)}>
            {panelOpen ? "閉じる" : "+ 画像を追加"}
          </button>
        </div>
      </header>

      <main className="main">
        <ImageMap points={points} clusters={clusters} loading={loading} />
        {panelOpen && (
          <UploadPanel
            images={images}
            uploading={uploading}
            onUpload={handleUpload}
            onDelete={handleDelete}
          />
        )}
      </main>

      {error && (
        <div className="error-toast" onClick={() => setError(null)}>
          {error}（クリックで閉じる）
        </div>
      )}
    </div>
  )
}
