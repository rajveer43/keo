+++
date = '{{ .Date }}'
draft = true
description = ''
# <title> tag: at most 54 characters (" | KEO" is added).
seoTitle = ''
# Search and share description: 140 to 160 characters.
seoDescription = ''
tags = []
# 1200x630 share image in the page bundle, e.g. 'og.png'; empty uses the site default.
image = ''
imageAlt = ''
title = '{{ replace .File.ContentBaseName "-" " " | title }}'
+++
