# Image for jinfer-pp (pipeline-parallel jinfer). Build from the repository root after:
#   mvn -f jota/pom.xml install -pl jota-distributed -am -DskipTests
#   mvn -f jinfer/pom.xml install -pl jinfer-cli -am -DskipTests   (package shades: jinfer-cli/target/jinfer.jar)
#   mvn -f jinfer/jinfer-distributed-kubernetes/pom.xml package dependency:copy-dependencies \
#       -DincludeArtifactIds=jota-distributed-api,jota-distributed -DoutputDirectory=target/lib
#   docker build -f jinfer/jinfer-distributed-kubernetes/src/main/docker/Dockerfile \
#       -t jinfer-pp:0.4.0 .   (podman works the same; --build-arg JINFER_JAR=... for another jar)
# The shaded jinfer jar keeps jota's packages as they are (no relocation), so the distributed jars
# sit next to it on the class path; ServiceLoader finds the distributed ModelProvider there.
FROM docker.io/library/eclipse-temurin:25-jre
ARG JINFER_JAR=jinfer/jinfer-cli/target/jinfer.jar
COPY ${JINFER_JAR} /app/jinfer.jar
COPY jinfer/jinfer-distributed-kubernetes/target/jinfer-distributed-kubernetes-0.4.0.jar /app/lib/
COPY jinfer/jinfer-distributed-kubernetes/target/lib/ /app/lib/
COPY jinfer/jinfer-distributed-kubernetes/src/main/docker/jinfer-pp.sh /app/jinfer-pp.sh
RUN chmod 0755 /app/jinfer-pp.sh && useradd --system --uid 10001 jinfer
USER 10001
ENTRYPOINT ["/app/jinfer-pp.sh"]
