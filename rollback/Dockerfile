ARG PARENT_IMAGE
FROM ${PARENT_IMAGE}
COPY proxy.py manifest.json /rollback/
ARG RECIPE_SHA256
ARG PARENT_IMAGE_ID
LABEL p6.step11.recipe_sha256=$RECIPE_SHA256 p6.step11.parent_image_id=$PARENT_IMAGE_ID
ENTRYPOINT ["python", "-u", "/rollback/proxy.py"]
