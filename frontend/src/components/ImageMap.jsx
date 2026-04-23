import { useMemo } from "react"
import { TransformWrapper, TransformComponent } from "react-zoom-pan-pinch"
import { API_BASE } from "../config"

const MAP_SIZE = 2000
const THUMB_SIZE = 80

// cosine similarity: >0.28 = high, 0.18-0.28 = mid, <0.18 = low
function confColor(score) {
  if (score >= 0.28) return "#4ade80"
  if (score >= 0.18) return "#facc15"
  return "#f87171"
}

const CLUSTER_COLORS = [
  "#6366f1", "#ec4899", "#10b981", "#f59e0b",
  "#3b82f6", "#ef4444", "#8b5cf6", "#06b6d4",
]

export function ImageMap({ points, clusters, loading }) {
  // filename → cluster info
  const clusterByFile = useMemo(() => {
    const map = {}
    clusters.forEach(c => c.members.forEach(fn => { map[fn] = c }))
    return map
  }, [clusters])

  // cluster label positions: horizontally centered, above the topmost image
  const clusterLabels = useMemo(() => {
    return clusters.map(c => {
      const members = points.filter(p => c.members.includes(p.filename))
      if (members.length === 0) return null
      const cx = members.reduce((s, p) => s + p.x, 0) / members.length
      const cy = Math.min(...members.map(p => p.y))
      return { ...c, cx, cy }
    }).filter(Boolean)
  }, [clusters, points])

  if (points.length === 0 && !loading) {
    return (
      <div className="map-empty">
        <p>画像がありません</p>
        <p className="map-empty-sub">画像をアップロードすると視覚的類似度でマッピングされます</p>
      </div>
    )
  }

  return (
    <div className="map-container">
      {loading && <div className="map-overlay">マップ計算中...</div>}
      <TransformWrapper initialScale={0.4} minScale={0.05} maxScale={8} centerOnInit>
        <TransformComponent
          wrapperStyle={{ width: "100%", height: "100%" }}
          contentStyle={{ width: MAP_SIZE, height: MAP_SIZE, position: "relative" }}
        >
          {/* image nodes */}
          {points.map(({ filename, x, y, objects }) => {
            const cluster = clusterByFile[filename]
            const color = cluster
              ? CLUSTER_COLORS[cluster.id % CLUSTER_COLORS.length]
              : "rgba(255,255,255,0.15)"
            return (
              <ImageNode
                key={filename}
                filename={filename}
                x={x}
                y={y}
                borderColor={color}
                objects={objects ?? []}
              />
            )
          })}
          {/* cluster labels — rendered last so they appear above images */}
          {clusterLabels.map(c => {
            const color = CLUSTER_COLORS[c.id % CLUSTER_COLORS.length]
            return (
              <div
                key={`cluster-${c.id}`}
                className="cluster-label"
                style={{
                  left: c.cx * MAP_SIZE,
                  top: c.cy * MAP_SIZE - THUMB_SIZE - 36,
                  color,
                  borderColor: color,
                }}
              >
                {c.label}
                {c.confidence != null && (
                  <span
                    className="cluster-conf"
                    style={{ color: confColor(c.confidence) }}
                  >
                    {Math.round(c.confidence * 100)}%
                  </span>
                )}
              </div>
            )
          })}
        </TransformComponent>
      </TransformWrapper>
    </div>
  )
}

function ImageNode({ filename, x, y, borderColor, objects }) {
  return (
    <div
      className="image-node"
      style={{
        left: x * MAP_SIZE - THUMB_SIZE / 2,
        top: y * MAP_SIZE - THUMB_SIZE / 2,
      }}
    >
      <img
        src={`${API_BASE}/uploads/${encodeURIComponent(filename)}`}
        alt={filename}
        draggable={false}
        style={{ borderColor }}
      />
      <span className="image-node-label">{filename}</span>
      {objects.length > 0 && (
        <div className="image-node-tags">
          {objects.map(({ label, conf }) => (
            <span key={label} className="image-node-tag">
              {label}
              <span className="tag-conf" style={{ color: confColor(conf) }}>
                {Math.round(conf * 100)}%
              </span>
            </span>
          ))}
        </div>
      )}
    </div>
  )
}
