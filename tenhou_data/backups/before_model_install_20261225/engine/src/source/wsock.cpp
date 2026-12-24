#include <stdio.h>
#include <string.h>

#include "wsock.h"

#ifdef __GNUC__
#else
WSADATA wsaData;
//SOCKET sockp0;
struct sockaddr_in addrp;
struct sockaddr_in clientp;
int len;
//SOCKET sockp;
//int n;
BOOL yes = 1;
#endif

#ifdef __GNUC__
int socket_init(int port_id, int* sockfd, int* client_sockfd)
{
    struct sockaddr_in addr;

    socklen_t len = sizeof(struct sockaddr_in);
    struct sockaddr_in from_addr;

    if ((*sockfd = socket(AF_INET, SOCK_STREAM, 0)) < 0) {
        perror("socket");
    }

    addr.sin_family = AF_INET;
    addr.sin_port = htons(port_id);
    addr.sin_addr.s_addr = INADDR_ANY;

    if (bind(*sockfd, (struct sockaddr *) &addr, sizeof(addr)) < 0) {
        perror("bind");
				close(*sockfd);
				return 1;
    }
    if (listen(*sockfd, SOMAXCONN) < 0) {
        perror("listen");
    }
    if ((*client_sockfd = accept(*sockfd, (struct sockaddr *) &from_addr, &len)) < 0) {
        perror("accept");
    }
	return 0;
}
int socket_recv(int* client_sockfd, char *str, int len){
    int rsize;
	memset(str, 0, len);

    rsize = recv(*client_sockfd, str, len, 0);
	if (rsize == -1) {
        perror("recv");
	}
	return rsize;
}

int socket_send(int* client_sockfd, char *str, int len) {

    int ssize;

    ssize = send(*client_sockfd, str, len, 0);
	return ssize;
}

int socket_close(int* sockfd, int* client_sockfd) {

    close(*client_sockfd);
    close(*sockfd);

	return 0;
}
#else
int socket_init(int port_id, SOCKET &sockp0, SOCKET &sockp, char *buf, int buf_len)
{
	int len;

	// winsock2の初期化
	if (WSAStartup(MAKEWORD(2, 0), &wsaData) != 0) {
		return 1;
	}

	for (int i = 0; i < buf_len; i++)
		buf[i] = 0;

	// ソケットの作成
	sockp0 = socket(AF_INET, SOCK_STREAM, 0);
	if (sockp0 == INVALID_SOCKET) {
		fprintf(stderr, ("0 %d"), WSAGetLastError());
		return 1;
	}

	// ソケットの設定
	addrp.sin_family = AF_INET;
	addrp.sin_port = htons(port_id);
	addrp.sin_addr.S_un.S_addr = INADDR_ANY;

	// SO_REUSEADDRの設定
	setsockopt(sockp0,
		SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, sizeof(yes));

	if (bind(sockp0, (struct sockaddr *)&addrp, sizeof(addrp)) != 0) {
		fprintf(stderr, ("1 %d"), WSAGetLastError());
		return 1;
	}

	// TCPクライアントからの接続要求を待てる状態にする
	if (listen(sockp0, 1) != 0) {
		fprintf(stderr, ("2 %d"), WSAGetLastError());
		return 1;
	}
	// TCPクライアントからの接続要求を受け付ける
	len = sizeof(clientp);
	sockp = accept(sockp0, (struct sockaddr *)&clientp, &len);
	if (sockp == INVALID_SOCKET) {
		fprintf(stderr, ("3 %d"), WSAGetLastError());
	}
	fprintf(stderr, ("accepted\n"));
	return 0;
}

int socket_recv(SOCKET &sockp, char *str, int len){

	int n = recv(sockp, str, len, 0);

	return n;
}

int socket_send(SOCKET &sockp, char *str, int len) {

	//fprintf(stderr, "%s\n", str);

	send(sockp, str, len, 0);
	return 0;
}

int socket_close(SOCKET &sockp) {

	closesocket(sockp);
	WSACleanup();

	return 0;
}
#endif