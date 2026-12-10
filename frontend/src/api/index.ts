import axios from 'axios'

const api = axios.create({ baseURL: '/api' })

export interface Product {
  id: string
  name: string
  brand: string
  category: string
  price: number
  desc?: string
  img_url?: string
}

export interface RecommendItem {
  item_id: string
  name: string
  brand: string
  category: string
  price: number
  score: number
  recall_src: string
  reason: string
  evidence?: string
  img_url?: string
}

export interface UserBrief {
  id: string
  name: string
  role: string
  industry: string
}

export interface UserProfile {
  id: string
  name: string
  role: string
  industry: string
  company_scale: string
  avatar?: string
}

export interface Interaction {
  user_id: string
  product_id: string
  product_name: string
  category: string
  action: string
  timestamp: string
}

export interface CategoryPref {
  category: string
  count: number
  share: number
}

export const getProducts = (params: { page?: number; size?: number; category?: string; brand?: string; keyword?: string }) =>
  api.get('/products', { params }).then(r => r.data)

export const getProduct = (id: string) =>
  api.get(`/products/${id}`).then(r => r.data)

export const getRecommend = (params: { user_id: string; scene: string; size?: number }) =>
  api.get('/recommend', { params }).then(r => r.data.items)

export const getSimilarProducts = (id: string, size: number = 10) =>
  api.get(`/products/${id}/similar`, { params: { size } }).then(r => r.data.similar_items)

export const search = (params: { q: string; size?: number }) =>
  api.get('/search', { params }).then(r => r.data)

export const getUser = (id: string) =>
  api.get(`/users/${id}`).then(r => r.data)

export const getUsers = () =>
  api.get('/users').then(r => r.data as UserBrief[])
