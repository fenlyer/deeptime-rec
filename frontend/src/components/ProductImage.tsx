import { useState } from 'react'

interface Props {
  src?: string
  alt?: string
  height?: number
  style?: React.CSSProperties
}

/**
 * 商品图片。img_url 缺失或加载失败时显示占位块，避免 AntD Card 高度跳动。
 */
export default function ProductImage({ src, alt, height = 160, style }: Props) {
  const [broken, setBroken] = useState(false)

  if (!src || broken) {
    return (
      <div
        style={{
          height,
          background: '#f5f5f5',
          borderRadius: 8,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          color: '#bfbfbf',
          fontSize: 12,
          ...style,
        }}
      >
        暂无图片
      </div>
    )
  }

  return (
    <img
      src={src}
      alt={alt || ''}
      onError={() => setBroken(true)}
      style={{
        width: '100%',
        height,
        objectFit: 'contain',
        background: '#fff',
        borderRadius: 8,
        ...style,
      }}
    />
  )
}