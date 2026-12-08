# Официальный образ Nginx раздаёт страницу и обрабатывает шаблоны конфигурации.
FROM nginx:1.27-alpine
COPY index.html /usr/share/nginx/html/index.html
# При запуске образ подставляет переменную API_URL в этот шаблон.
COPY default.conf.template /etc/nginx/templates/default.conf.template
