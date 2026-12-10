import { useEffect, useState } from 'react'
import { useSearchParams, useNavigate } from 'react-router-dom'
import { List, Card, Tag, Typography, Spin, Empty } from 'antd'
import { search as searchApi } from '../api'
import ProductImage from '../components/ProductImage'

const { Text, Title } = Typography

export default function SearchResult({ userId: _userId }: { userId: string }) {
  const [params] = useSearchParams()
  const q = params.get('q') || ''
  const navigate = useNavigate()
  const [results, setResults] = useState<{ id: string; name: string; brand: string; category: string; price: number; score: number; img_url?: string }[]>([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    if (!q) return
    setLoading(true)
    searchApi({ q, size: 50 }).then(data => {
      setResults(data.items)
      setTotal(data.total)
    }).finally(() => setLoading(false))
  }, [q])

  if (loading) return <Spin size="large" style={{ display: 'block', margin: '120px auto' }} />

  return (
    <div>
      <Title level={3}>
        搜索：<Text style={{ color: '#1677ff' }}>"{q}"</Text>
        <Text type="secondary" style={{ fontSize: 14, marginLeft: 12 }}>共 {total} 个结果</Text>
      </Title>

      {results.length === 0 ? (
        <Empty description={`未找到与 "${q}" 相关的商品`} />
      ) : (
        <List
          dataSource={results}
          renderItem={item => (
            <Card
              hoverable
              style={{ marginBottom: 12, borderRadius: 12 }}
              onClick={() => navigate(`/product/${item.id}`)}
            >
              <div style={{ display: 'flex', gap: 16, alignItems: 'center' }}>
                <div style={{ width: 80, flexShrink: 0 }}>
                  <ProductImage src={item.img_url} alt={item.name} height={80} />
                </div>
                <div style={{ flex: 1 }}>
                  <Text strong style={{ fontSize: 16 }}>{item.name}</Text>
                  <div style={{ marginTop: 4 }}>
                    <Text type="secondary">{item.brand} · {item.category}</Text>
                    <Tag style={{ marginLeft: 8 }} color="green">匹配度 {(item.score * 100).toFixed(0)}%</Tag>
                  </div>
                </div>
                <Text strong style={{ color: '#1677ff', fontSize: 18, flexShrink: 0 }}>
                  ¥{item.price.toLocaleString()}
                </Text>
              </div>
            </Card>
          )}
        />
      )}
    </div>
  )
}
