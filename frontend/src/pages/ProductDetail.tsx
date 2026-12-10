import { useEffect, useState } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import {
  Row, Col, Card, Tag, Typography, Descriptions, Spin, Breadcrumb, Button, Divider,
} from 'antd'
import {
  ShoppingCartOutlined, StarOutlined, QuestionCircleOutlined,
} from '@ant-design/icons'
import { getProduct, getSimilarProducts, getRecommend, Product, RecommendItem } from '../api'
import ProductImage from '../components/ProductImage'

const { Title, Text } = Typography

const channelColors: Record<string, string> = {
  main: '#1677ff', aux: '#722ed1', both: '#13c2c2', hot: '#fa541c',
}

const channelNames: Record<string, string> = {
  main: '相似用户偏好', aux: '共现购买', both: '综合协同', hot: '热门推荐',
}

export default function ProductDetail({ userId }: { userId: string }) {
  const { id } = useParams<{ id: string }>()
  const navigate = useNavigate()
  const [product, setProduct] = useState<Product | null>(null)
  const [recommendItems, setRecommendItems] = useState<RecommendItem[]>([])
  const [similarItems, setSimilarItems] = useState<Product[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    if (!id) return
    setLoading(true)
    Promise.all([
      getProduct(id),
      getRecommend({ user_id: userId, scene: `detail_${id}`, size: 6 }),
      getSimilarProducts(id, 10),
    ]).then(([prod, recs, similar]) => {
      setProduct(prod)
      setRecommendItems(recs || [])
      setSimilarItems(similar || [])
    }).catch(err => {
      console.error('[ProductDetail] 加载失败', err)
    }).finally(() => setLoading(false))
  }, [id, userId])

  if (loading) return <Spin size="large" style={{ display: 'block', margin: '120px auto' }} />
  if (!product) return <div>商品不存在</div>

  return (
    <div>
      <Breadcrumb style={{ marginBottom: 16 }} items={[
        { title: <a onClick={() => navigate('/')}>首页</a> },
        { title: product.category },
        { title: product.name },
      ]} />

      <Card style={{ borderRadius: 12, marginBottom: 24 }}>
        <Row gutter={[32, 24]}>
          <Col xs={24} md={10}>
            <div style={{ background: '#fafafa', borderRadius: 12, display: 'flex', alignItems: 'center', justifyContent: 'center', height: 360, padding: 12 }}>
              <ProductImage src={product.img_url} alt={product.name} height={340} />
            </div>
          </Col>
          <Col xs={24} md={14}>
            <Title level={3}>{product.name}</Title>
            <div style={{ marginBottom: 16 }}>
              <Tag color="blue">{product.brand}</Tag>
              <Tag color="green">{product.category}</Tag>
            </div>

            <div style={{ background: '#fff7e6', padding: '16px 20px', borderRadius: 8, marginBottom: 20 }}>
              <Text style={{ fontSize: 28, fontWeight: 700, color: '#cf1322' }}>
                ¥{product.price.toLocaleString()}
              </Text>
            </div>

            <Descriptions column={1} size="small" bordered style={{ marginBottom: 20 }}>
              <Descriptions.Item label="品牌">{product.brand}</Descriptions.Item>
              <Descriptions.Item label="类目">{product.category}</Descriptions.Item>
            </Descriptions>

            <Text type="secondary">{product.desc || '暂无商品描述'}</Text>

            <div style={{ marginTop: 20, display: 'flex', gap: 12 }}>
              <Button type="primary" size="large" icon={<ShoppingCartOutlined />}>
                立即询价
              </Button>
              <Button size="large" icon={<StarOutlined />}>收藏</Button>
            </div>
          </Col>
        </Row>
      </Card>

      {/* recommendation explanation section */}
      {recommendItems.length > 0 && (
        <Card
          title={<span><QuestionCircleOutlined style={{ marginRight: 8 }} />为什么推荐这些商品？</span>}
          style={{ borderRadius: 12, marginBottom: 24 }}
        >
          {recommendItems.map((item, idx) => (
            <div key={idx} style={{
              padding: '12px 16px', marginBottom: 8, background: '#f6ffed',
              borderRadius: 8, border: '1px solid #b7eb8f',
            }}>
              <Text strong style={{ color: '#389e0d' }}>#{idx + 1}</Text>
              <Tag color={channelColors[item.recall_src] || '#888'} style={{ marginLeft: 8 }}>
                {channelNames[item.recall_src] || item.recall_src}
              </Tag>
              <Text style={{ marginLeft: 12 }}>{item.reason}</Text>
              {item.evidence && (
                <div style={{ marginTop: 4 }}>
                  <Text type="secondary" style={{ fontSize: 12 }}>📎 {item.evidence}</Text>
                </div>
              )}
            </div>
          ))}
        </Card>
      )}

      {/* similar products (from /api/products/{id}/similar) */}
      {similarItems.length > 0 && (
        <>
          <Divider orientation="left">看了又看（共现相似商品）</Divider>
          <Row gutter={[16, 16]}>
            {similarItems.map(item => (
              <Col key={item.id} xs={24} sm={12} md={8} lg={6}>
                <Card
                  hoverable
                  style={{ borderRadius: 12 }}
                  onClick={() => navigate(`/product/${item.id}`)}
                  cover={<ProductImage src={item.img_url} alt={item.name} height={130} style={{ borderRadius: '12px 12px 0 0' }} />}
                >
                  <Card.Meta
                    title={<Text ellipsis={{ tooltip: item.name }} style={{ fontSize: 13 }}>{item.name}</Text>}
                    description={
                      <div>
                        <Text strong style={{ color: '#1677ff' }}>¥{item.price.toLocaleString()}</Text>
                        <div style={{ marginTop: 4 }}>
                          <Text type="secondary" style={{ fontSize: 11 }}>{item.brand}</Text>
                        </div>
                      </div>
                    }
                  />
                </Card>
              </Col>
            ))}
          </Row>
        </>
      )}
    </div>
  )
}
