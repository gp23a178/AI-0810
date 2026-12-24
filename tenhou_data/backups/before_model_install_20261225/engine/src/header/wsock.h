#pragma once

#ifndef WSOCK_H_
#define WSOCK_H_

#ifdef __GNUC__
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
#include <arpa/inet.h>

int socket_init(int port_id, int* sockfd, int* client_slckfd);
int socket_recv(int* client_slckfd, char *str, int len);
int socket_send(int* client_slckfd, char *str, int len);
int socket_close(int* sockfd, int* client_slckfd);
#else
#include <winsock2.h>
#include <windows.h>

int socket_init(int port_id, SOCKET &sockp0, SOCKET &sockp, char *buf, int buf_len);
int socket_recv(SOCKET &sockp, char *str, int len);
int socket_send(SOCKET &sockp, char *str, int len);
int socket_close(SOCKET &sockp);
#endif

#endif //WSOCK_H_