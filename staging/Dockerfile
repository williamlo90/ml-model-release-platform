ARG PARENT_IMAGE
FROM ${PARENT_IMAGE}
COPY server.py manifest.json /stage/
ARG STAGING_SHA256
ARG PARENT_IMAGE_ID
LABEL p6.step8.staging_sha256=$STAGING_SHA256 p6.step8.parent_image_id=$PARENT_IMAGE_ID
ENTRYPOINT ["python", "-u", "/stage/server.py"]
