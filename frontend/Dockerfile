# Multi-stage build: Node only exists in the builder stage; the final
# image is just nginx + the static build + the proxy config (nginx.conf),
# which also removes the need for CORS on the backend — see nginx.conf.
FROM node:20-slim AS builder
WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY . .
RUN npm run build

FROM nginx:1.27-alpine
COPY --from=builder /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80
