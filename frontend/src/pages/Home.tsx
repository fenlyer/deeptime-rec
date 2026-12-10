import { useEffect, useState } from 'react'
import { Row, Col, Card, Tag, Typography, Spin, Empty, Tabs, Select } from 'antd'
import {
  FireOutlined, ThunderboltOutlined, TeamOutlined, SwapOutlined,
} from '@ant-design/icons'
import { useNavigate } from 'react-router-dom'
import { getRecommend, getProducts, RecommendItem, Product } from '../api'
import ProductImage from '../components/ProductImage'

const { Meta } = Card
const { Text, Title } = Typography

// 论文 5.4.4：召回来源四类
const channelIcons: Record<string, React.ReactNode> = {
  main: <TeamOutlined />,      // 主路：与您偏好相似的用户也关注
  aux: <SwapOutlined />,       // 辅路：常与您交互过的商品一起被购买
  both: <SwapOutlined />,      // 两路共同
  hot: <FireOutlined />,       // 热度榜兜底
}

const channelNames: Record<string, string> = {
  main: '相似用户偏好',
  aux: '共现购买',
  both: '综合协同',
  hot: '热门推荐',
}

const channelColors: Record<string, string> = {
  main: '#1677ff',
  aux: '#722ed1',
  both: '#13c2c2',
  hot: '#fa541c',
}

function ProductCard({ item, onClick }: { item: RecommendItem; onClick: () => void }) {
  return (
    <Card
      hoverable
      style={{ height: '100%', borderRadius: 12, overflow: 'hidden' }}
      onClick={onClick}
      cover={<ProductImage src={item.img_url} alt={item.name} height={150} style={{ borderRadius: '12px 12px 0 0' }} />}
    >
      <Meta
        title={<Text ellipsis={{ tooltip: item.name }}>{item.name}</Text>}
        description={
          <div>
            <div style={{ marginBottom: 8 }}>
              <Text strong style={{ color: '#1677ff', fontSize: 16 }}>
                ¥{item.price.toLocaleString()}
              </Text>
              <Text type="secondary" style={{ marginLeft: 8 }}>{item.brand}</Text>
            </div>
            <Tag color={channelColors[item.recall_src] || '#888'} icon={channelIcons[item.recall_src]}>
              {channelNames[item.recall_src] || item.recall_src}
            </Tag>
            <div style={{ marginTop: 8, background: '#fff7e6', padding: '6px 10px', borderRadius: 6, border: '1px solid #ffe58f' }}>
              <Text type="secondary" style={{ fontSize: 12 }}>💡 {item.reason}</Text>
              {item.evidence && (
                <div style={{ marginTop: 4 }}>
                  <Text type="secondary" style={{ fontSize: 11, color: '#8c8c8c' }}>📎 {item.evidence}</Text>
                </div>
              )}
            </div>
          </div>
        }
      />
    </Card>
  )
}

export default function Home({ userId }: { userId: string }) {
  const [recItems, setRecItems] = useState<RecommendItem[]>([])
  const [hotItems, setHotItems] = useState<Product[]>([])
  const [loading, setLoading] = useState(true)
  const navigate = useNavigate()

  useEffect(() => {
    setLoading(true)
    Promise.all([
      getRecommend({ user_id: userId, scene: 'home', size: 12 }),
      getProducts({ page: 1, size: 8 }),
    ]).then(([rec, hot]) => {
      // getRecommend 已返回 items 数组；getProducts 返回完整响应体
      setRecItems(rec || [])
      setHotItems(hot.items || [])
    }).catch(err => {
      console.error('[Home] 推荐/商品加载失败', err)
    }).finally(() => setLoading(false))
  }, [userId])

  if (loading) return <Spin size="large" style={{ display: 'block', margin: '120px auto' }} />

  return (
    <div>
      <Title level={3} style={{ marginBottom: 24 }}>
        <ThunderboltOutlined style={{ color: '#1677ff', marginRight: 8 }} />
        为你推荐
        <Text type="secondary" style={{ fontSize: 14, marginLeft: 12 }}>
          基于多路召回 · 深度排序 · 可解释推荐
        </Text>
      </Title>

      {recItems.length === 0 ? (
        <Empty description="暂无推荐数据" />
      ) : (
        <Row gutter={[16, 16]}>
          {recItems.map(item => (
            <Col key={item.item_id} xs={24} sm={12} md={8} lg={6}>
              <ProductCard item={item} onClick={() => navigate(`/product/${item.item_id}`)} />
            </Col>
          ))}
        </Row>
      )}

      <Title level={3} style={{ marginTop: 48, marginBottom: 24 }}>
        <FireOutlined style={{ color: '#fa541c', marginRight: 8 }} />
        热门商品
      </Title>
      <Row gutter={[16, 16]}>
        {hotItems.map(p => (
          <Col key={p.id} xs={24} sm={12} md={8} lg={6}>
            <Card
              hoverable
              style={{ borderRadius: 12 }}
              onClick={() => navigate(`/product/${p.id}`)}
              cover={<ProductImage src={p.img_url} alt={p.name} height={150} style={{ borderRadius: '12px 12px 0 0' }} />}
            >
              <Meta
                title={<Text ellipsis={{ tooltip: p.name }}>{p.name}</Text>}
                description={
                  <div>
                    <Text strong style={{ color: '#1677ff' }}>¥{p.price.toLocaleString()}</Text>
                    <Text type="secondary" style={{ marginLeft: 8 }}>{p.brand}</Text>
                  </div>
                }
              />
            </Card>
          </Col>
        ))}
      </Row>
    </div>
  )
}
